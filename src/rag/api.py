"""API REST (FastAPI)."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from . import __version__
from .container import Components, build_components
from .ingestion.loaders import SUPPORTED_EXTENSIONS, load_file
from .llm.http import ProviderError
from .models import Principal, SourceDocument
from .security.auth import AuthError, TokenVerifier, has_permission

bearer = HTTPBearer(auto_error=False)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=10_000)
    filters: dict[str, Any] | None = None
    top_k: int | None = Field(None, ge=1, le=20)
    mode: Literal["standard", "agentic"] = "standard"


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=10_000)
    filters: dict[str, Any] | None = None
    top_k: int | None = Field(None, ge=1, le=50)


class DevTokenRequest(BaseModel):
    user: str = Field(..., min_length=1, max_length=100)
    groups: list[str] = Field(default_factory=list)
    roles: list[str] = Field(default_factory=list)


class FeedbackRequest(BaseModel):
    trace_id: str
    rating: Literal["up", "down"]
    comment: str | None = Field(None, max_length=2000)


def create_app(components: Components | None = None) -> FastAPI:
    c = components or build_components()
    verifier = TokenVerifier(c.settings)
    app = FastAPI(title="RAG", version=__version__,
                  description="RAG sécurisé : droits hérités de la source, réponses sourcées, traçabilité.")
    app.state.components = c

    def current_user(request: Request,
                     creds: HTTPAuthorizationCredentials | None = Depends(bearer)) -> Principal:
        if creds is None:
            raise HTTPException(401, "Authentification requise", headers={"WWW-Authenticate": "Bearer"})
        try:
            return verifier.verify(creds.credentials)
        except AuthError as exc:
            c.audit.log("anonymous", "auth.denied", request.url.path, reason=str(exc)[:200])
            raise HTTPException(401, "Jeton invalide ou expiré", headers={"WWW-Authenticate": "Bearer"}) from exc

    def require(permission: str):
        def dep(user: Principal = Depends(current_user)) -> Principal:
            if not has_permission(user, permission):
                c.audit.log(user.user_id, "rbac.denied", permission)
                raise HTTPException(403, f"Permission requise : {permission}")
            return user
        return dep

    if c.settings.dev_ui:
        if c.settings.auth_mode != "hs256":
            raise ValueError("RAG_DEV_UI n'est possible qu'en mode hs256 (développement)")
        import warnings
        from importlib.resources import files

        from fastapi.responses import HTMLResponse

        from .security.auth import create_dev_token

        warnings.warn("RAG_DEV_UI=true : page de test active, à ne jamais activer en production.", stacklevel=2)
        page = (files("rag") / "web" / "index.html").read_text(encoding="utf-8")

        @app.get("/", response_class=HTMLResponse, include_in_schema=False)
        def dev_page() -> str:
            return page

        @app.post("/dev/token", include_in_schema=False)
        def dev_token(req: DevTokenRequest) -> dict[str, str]:
            return {"token": create_dev_token(c.settings, req.user, req.groups, req.roles, ttl_s=900)}

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__, "documents": len(c.index.doc_chunks),
                "llm": c.settings.llm_provider, "embeddings": c.settings.embedding_provider,
                "data_region": c.settings.data_region}

    @app.post("/query")
    def query(req: QueryRequest, user: Principal = Depends(current_user)) -> dict[str, Any]:
        engine = c.agent if req.mode == "agentic" else c.pipeline
        try:
            return engine.ask(req.question, user, req.filters, req.top_k).to_dict()
        except ProviderError as exc:
            raise HTTPException(502, f"Fournisseur d'embeddings ({c.settings.embedding_provider}) : {exc}") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/search")
    def search(req: SearchRequest, user: Principal = Depends(current_user)) -> dict[str, Any]:
        try:
            result = c.retriever.retrieve(req.query, user, req.filters, req.top_k)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        c.audit.log(user.user_id, "search", None, documents=sorted({h.doc_id for h in result.hits}))
        return {"hits": [
            {"doc_id": h.doc_id, "chunk_id": h.chunk_id, "title": h.title, "uri": h.uri, "score": round(h.score, 4),
             "scores": h.scores, "page": h.metadata.get("page"), "snippet": h.text[:300]}
            for h in result.hits
        ]}

    @app.get("/documents/{doc_id:path}")
    def get_document(doc_id: str, user: Principal = Depends(current_user)) -> dict[str, Any]:
        """Cible des citations : n'est servi que si l'utilisateur a le droit de lire le document."""
        if not c.store.can_read(user, doc_id):
            c.audit.log(user.user_id, "document.access_denied", doc_id)
            raise HTTPException(404, "Document introuvable")  # 404 : ne révèle pas l'existence
        doc = c.store.get_document(doc_id)
        c.audit.log(user.user_id, "document.read", doc_id)
        return {"id": doc.id, "title": doc.title, "uri": doc.uri, "source": doc.source,
                "metadata": doc.metadata, "updated_at": doc.updated_at}

    @app.post("/feedback")
    def feedback(req: FeedbackRequest, user: Principal = Depends(current_user)) -> dict[str, str]:
        owner = c.store.trace_owner(req.trace_id)
        if owner is None or owner != user.user_id:
            raise HTTPException(404, "Trace introuvable")
        c.store.add_feedback(req.trace_id, user.user_id, 1 if req.rating == "up" else -1, req.comment)
        c.audit.log(user.user_id, "feedback", req.trace_id, rating=req.rating)
        return {"status": "enregistré"}

    @app.post("/admin/documents", status_code=201)
    async def upload_document(
        file: UploadFile = File(...),
        groups: str = Form("", description="Groupes autorisés, séparés par des virgules ('*' = tous)"),
        users: str = Form("", description="Utilisateurs autorisés, séparés par des virgules"),
        doc_id: str | None = Form(None),
        user: Principal = Depends(require("documents:write")),
    ) -> dict[str, Any]:
        name = Path(file.filename or "document.txt").name
        suffix = Path(name).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise HTTPException(415, f"Format non pris en charge : {suffix}")
        data = await file.read()
        if len(data) > 50 * 1024 * 1024:
            raise HTTPException(413, "Fichier trop volumineux (> 50 Mo)")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / name
            path.write_bytes(data)
            title, pages, meta = load_file(path)
        doc = SourceDocument(
            id=doc_id or f"upload:{name}", source="upload", title=title, pages=pages, uri=None,
            allowed_users=[u.strip() for u in users.split(",") if u.strip()],
            allowed_groups=[g.strip() for g in groups.split(",") if g.strip()],
            metadata={**meta, "uploaded_by": user.user_id},
        )
        result = c.ingestor.ingest(doc, actor=user.user_id)
        if result.status == "skipped":
            raise HTTPException(422, result.reason or "Document refusé")
        return result.__dict__

    @app.get("/admin/documents")
    def list_documents(source: str | None = None,
                       user: Principal = Depends(require("documents:list"))) -> list[dict[str, Any]]:
        return [{"id": d.id, "title": d.title, "source": d.source, "groups": d.allowed_groups,
                 "users": d.allowed_users, "updated_at": d.updated_at} for d in c.store.list_documents(source)]

    @app.delete("/admin/documents/{doc_id:path}")
    def delete_document(doc_id: str, reason: str = "",
                        user: Principal = Depends(require("documents:delete"))) -> dict[str, Any]:
        if not c.ingestor.delete(doc_id, actor=user.user_id, reason=reason):
            raise HTTPException(404, "Document introuvable")
        return {"deleted": doc_id}

    @app.get("/admin/privacy/search")
    def privacy_search(term: str, user: Principal = Depends(require("privacy:manage"))) -> dict[str, Any]:
        """Aide au DPO : documents mentionnant une personne (demande d'accès / d'effacement)."""
        if len(term) < 3:
            raise HTTPException(400, "Terme trop court")
        docs = c.store.find_documents_containing(term)
        c.audit.log(user.user_id, "privacy.search", None, matches=len(docs))
        return {"documents": docs}

    @app.delete("/admin/privacy/users/{user_id}")
    def erase_user_data(user_id: str, user: Principal = Depends(require("privacy:manage"))) -> dict[str, Any]:
        deleted = c.store.delete_user_data(user_id)
        c.audit.log(user.user_id, "privacy.user_erased", user_id, **deleted)
        return {"user_id": user_id, "deleted": deleted}

    @app.post("/admin/privacy/purge")
    def purge(user: Principal = Depends(require("privacy:manage"))) -> dict[str, Any]:
        cutoff = time.time() - c.settings.trace_retention_days * 86400
        n = c.store.purge_traces(cutoff)
        c.audit.log(user.user_id, "privacy.retention_purge", None, traces=n)
        return {"purged_traces": n, "retention_days": c.settings.trace_retention_days}

    @app.get("/admin/traces")
    def list_traces(limit: int = 50, user_id: str | None = None, abstained: bool | None = None,
                    user: Principal = Depends(require("traces:read"))) -> list[dict[str, Any]]:
        return c.store.list_traces(min(limit, 500), user_id, abstained)

    @app.get("/admin/traces/{trace_id}")
    def get_trace(trace_id: str, user: Principal = Depends(require("traces:read"))) -> dict[str, Any]:
        trace = c.store.get_trace(trace_id)
        if trace is None:
            raise HTTPException(404, "Trace introuvable")
        return {**trace, "feedback": c.store.trace_feedback(trace_id)}

    @app.get("/admin/metrics")
    def metrics(window: int = 1000, user: Principal = Depends(require("traces:read"))) -> dict[str, Any]:
        return c.store.metrics(min(window, 100_000))

    @app.get("/admin/audit")
    def audit_tail(limit: int = 100, user: Principal = Depends(require("audit:read"))) -> list[dict[str, Any]]:
        return c.audit.tail(min(limit, 1000))

    @app.get("/admin/audit/verify")
    def audit_verify(user: Principal = Depends(require("audit:read"))) -> dict[str, Any]:
        return c.audit.verify()

    return app
