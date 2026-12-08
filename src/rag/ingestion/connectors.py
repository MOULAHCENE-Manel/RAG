"""Connecteurs de sources. Chacun fournit les documents AVEC les droits de la source.

- FilesystemConnector : partages de fichiers ; droits via fichiers `_acl.json` (hérités par
  dossier, comme NTFS) ou `<fichier>.acl.json` (surcharge au niveau fichier).
- ConfluenceConnector : pages d'un espace Confluence Cloud + restrictions de lecture.
- SharePointConnector : bibliothèque SharePoint / OneDrive via Microsoft Graph + permissions.

Les connecteurs Confluence et SharePoint suivent les API publiques documentées ; ils sont à
valider sur votre tenant (pagination, groupes imbriqués, liens de partage) avant production.
"""

from __future__ import annotations

import json
import logging
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Protocol

import httpx

from ..models import EVERYONE, SourceDocument
from .loaders import SUPPORTED_EXTENSIONS, html_to_text, load_file

log = logging.getLogger(__name__)


class Connector(Protocol):
    source_name: str

    def iter_documents(self) -> Iterator[SourceDocument]: ...


# Système de fichiers
class FilesystemConnector:
    ACL_DIR_FILE = "_acl.json"
    ACL_SUFFIX = ".acl.json"

    def __init__(self, root: str | Path, source_name: str = "fs", uri_prefix: str | None = None) -> None:
        self.root = Path(root).resolve()
        self.source_name = source_name
        self.uri_prefix = uri_prefix

    def _read_acl(self, path: Path) -> dict[str, Any] | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.error("ACL illisible %s : %s (document refusé)", path, exc)
            return {"groups": [], "users": []}
        return data

    def resolve_acl(self, file: Path) -> dict[str, Any]:
        """Le fichier d'ACL le plus proche l'emporte (fichier > dossier > dossier parent...)."""
        sidecar = file.with_name(file.name + self.ACL_SUFFIX)
        if sidecar.exists():
            return self._read_acl(sidecar) or {}
        directory = file.parent
        while True:
            candidate = directory / self.ACL_DIR_FILE
            if candidate.exists():
                return self._read_acl(candidate) or {}
            if directory == self.root or self.root not in directory.parents:
                return {}
            directory = directory.parent

    def iter_documents(self) -> Iterator[SourceDocument]:
        for file in sorted(self.root.rglob("*")):
            if not file.is_file() or file.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            rel = file.relative_to(self.root).as_posix()
            acl = self.resolve_acl(file)
            try:
                title, pages, meta = load_file(file)
            except Exception as exc:
                log.error("Lecture impossible %s : %s", file, exc)
                continue
            top = rel.split("/")[0] if "/" in rel else ""
            yield SourceDocument(
                id=f"{self.source_name}:{rel}",
                source=self.source_name,
                title=title,
                pages=pages,
                uri=f"{self.uri_prefix.rstrip('/')}/{rel}" if self.uri_prefix else file.as_uri(),
                allowed_users=list(acl.get("users", [])),
                allowed_groups=list(acl.get("groups", [])),
                metadata={**meta, "path": rel, "folder": top, **acl.get("metadata", {})},
            )


# Confluence Cloud
class ConfluenceConnector:
    """Restrictions de lecture de page → ACL. Sans restriction, la page hérite des droits de
    l'espace, à fournir via `space_groups` (l'API des permissions d'espace exige un compte admin)."""

    def __init__(self, base_url: str, email: str, api_token: str, space_key: str,
                 space_groups: list[str] | None = None, client: httpx.Client | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.space_key = space_key
        self.space_groups = space_groups or []
        self.source_name = f"confluence:{space_key}"
        self.client = client or httpx.Client(auth=(email, api_token), timeout=60)

    def iter_documents(self) -> Iterator[SourceDocument]:
        start, limit = 0, 50
        expand = ("body.storage,version,ancestors,restrictions.read.restrictions.user,"
                  "restrictions.read.restrictions.group")
        while True:
            resp = self.client.get(f"{self.base_url}/wiki/rest/api/content", params={
                "spaceKey": self.space_key, "type": "page", "status": "current",
                "expand": expand, "start": start, "limit": limit,
            })
            resp.raise_for_status()
            data = resp.json()
            for page in data.get("results", []):
                yield self._to_document(page)
            if data.get("size", 0) < limit:
                break
            start += limit

    def _to_document(self, page: dict[str, Any]) -> SourceDocument:
        read = page.get("restrictions", {}).get("read", {}).get("restrictions", {})
        users = [u.get("accountId") for u in read.get("user", {}).get("results", []) if u.get("accountId")]
        groups = [g.get("name") for g in read.get("group", {}).get("results", []) if g.get("name")]
        if not users and not groups:
            groups = list(self.space_groups)
        _, text = html_to_text(page.get("body", {}).get("storage", {}).get("value", ""))
        webui = page.get("_links", {}).get("webui", "")
        return SourceDocument(
            id=f"{self.source_name}:{page['id']}",
            source=self.source_name,
            title=page.get("title", ""),
            pages=[(None, text)],
            uri=f"{self.base_url}/wiki{webui}" if webui else None,
            allowed_users=users,
            allowed_groups=groups,
            metadata={"type": "confluence", "space": self.space_key,
                      "version": page.get("version", {}).get("number")},
        )


# SharePoint (Graph)
class SharePointConnector:
    """Fichiers d'une bibliothèque SharePoint et leurs permissions (Microsoft Graph, app-only).

    Les groupes sont identifiés par leur object ID Entra ID, c'est-à-dire la valeur présente
    dans la claim `groups` des jetons Entra ID : les ACL correspondent sans table de conversion.
    Un lien de partage « organisation » donne accès à tout utilisateur authentifié ("*").
    """

    GRAPH = "https://graph.microsoft.com/v1.0"

    def __init__(self, tenant_id: str, client_id: str, client_secret: str, site_id: str,
                 drive_id: str | None = None, client: httpx.Client | None = None) -> None:
        self.tenant_id, self.client_id, self.client_secret = tenant_id, client_id, client_secret
        self.site_id = site_id
        self.drive_id = drive_id
        self.source_name = f"sharepoint:{site_id}"
        self.client = client or httpx.Client(timeout=60)
        self._token: str | None = None

    def _headers(self) -> dict[str, str]:
        if self._token is None:
            resp = self.client.post(
                f"https://login.microsoftonline.com/{self.tenant_id}/oauth2/v2.0/token",
                data={"client_id": self.client_id, "client_secret": self.client_secret,
                      "scope": "https://graph.microsoft.com/.default", "grant_type": "client_credentials"},
            )
            resp.raise_for_status()
            self._token = resp.json()["access_token"]
        return {"Authorization": f"Bearer {self._token}"}

    def _get(self, url: str) -> dict[str, Any]:
        resp = self.client.get(url if url.startswith("http") else f"{self.GRAPH}{url}", headers=self._headers())
        resp.raise_for_status()
        return resp.json()

    def _drive_root(self) -> str:
        return f"/drives/{self.drive_id}" if self.drive_id else f"/sites/{self.site_id}/drive"

    def _walk(self, item_path: str) -> Iterator[dict[str, Any]]:
        url: str | None = f"{item_path}/children"
        while url:
            data = self._get(url)
            for item in data.get("value", []):
                if "folder" in item:
                    yield from self._walk(f"{self._drive_root()}/items/{item['id']}")
                elif "file" in item:
                    yield item
            url = data.get("@odata.nextLink")

    @staticmethod
    def permissions_to_acl(perms: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
        users: set[str] = set()
        groups: set[str] = set()
        for p in perms:
            link = p.get("link") or {}
            if link.get("scope") == "organization":
                groups.add(EVERYONE)
            identities = [p.get("grantedToV2") or {}] + list(p.get("grantedToIdentitiesV2") or [])
            for ident in identities:
                if ident.get("group", {}).get("id"):
                    groups.add(ident["group"]["id"])
                if ident.get("siteGroup", {}).get("id"):
                    groups.add(f"sp-sitegroup:{ident['siteGroup']['id']}")
                if ident.get("user", {}).get("id"):
                    users.add(ident["user"]["id"])
        return sorted(users), sorted(groups)

    def iter_documents(self) -> Iterator[SourceDocument]:
        root = self._drive_root()
        for item in self._walk(f"{root}/root"):
            name = item.get("name", "")
            suffix = Path(name).suffix.lower()
            if suffix not in SUPPORTED_EXTENSIONS:
                continue
            perms = self._get(f"{root}/items/{item['id']}/permissions").get("value", [])
            users, groups = self.permissions_to_acl(perms)
            content = self.client.get(f"{self.GRAPH}{root}/items/{item['id']}/content",
                                      headers=self._headers(), follow_redirects=True)
            content.raise_for_status()
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / f"doc{suffix}"
                path.write_bytes(content.content)
                title, pages, meta = load_file(path)
            yield SourceDocument(
                id=f"{self.source_name}:{item['id']}",
                source=self.source_name,
                title=title if title != "doc" else Path(name).stem,
                pages=pages,
                uri=item.get("webUrl"),
                allowed_users=users,
                allowed_groups=groups,
                metadata={**meta, "name": name, "modified": item.get("lastModifiedDateTime")},
            )
