"""Authentification SSO (JWT / OIDC) et contrôle d'accès par rôles (RBAC).

Deux niveaux de contrôle complémentaires :
- RBAC : ce que l'utilisateur peut FAIRE (interroger, ingérer, supprimer, auditer...) ;
- ACL documentaires (voir storage.allowed_doc_ids) : ce que l'utilisateur peut VOIR, hérité de la source.

Le rôle admin ne contourne PAS les ACL documentaires (moindre privilège) : un administrateur
technique ne voit pas les grilles de salaire s'il n'est pas dans le groupe RH.
"""

from __future__ import annotations

import time
from typing import Any

import jwt

from ..config import Settings
from ..models import Principal

ROLE_ADMIN = "admin"
ROLE_INGESTOR = "ingestor"
ROLE_AUDITOR = "auditor"
ROLE_DPO = "dpo"

PERMISSIONS: dict[str, frozenset[str]] = {
    "documents:write": frozenset({ROLE_ADMIN, ROLE_INGESTOR}),
    "documents:delete": frozenset({ROLE_ADMIN, ROLE_INGESTOR, ROLE_DPO}),
    "documents:list": frozenset({ROLE_ADMIN, ROLE_INGESTOR, ROLE_AUDITOR, ROLE_DPO}),
    "traces:read": frozenset({ROLE_ADMIN, ROLE_AUDITOR}),
    "audit:read": frozenset({ROLE_ADMIN, ROLE_AUDITOR}),
    "privacy:manage": frozenset({ROLE_ADMIN, ROLE_DPO}),
}


class AuthError(Exception):
    pass


def has_permission(principal: Principal, permission: str) -> bool:
    return bool(principal.roles & PERMISSIONS.get(permission, frozenset()))


def _as_set(value: Any) -> frozenset[str]:
    if value is None:
        return frozenset()
    if isinstance(value, str):
        return frozenset(v for v in value.replace(",", " ").split() if v)
    return frozenset(str(v) for v in value)


class TokenVerifier:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._jwks_client = None
        if settings.auth_mode == "oidc":
            if not settings.oidc_jwks_url:
                raise ValueError("RAG_OIDC_JWKS_URL est requis en mode oidc")
            self._jwks_client = jwt.PyJWKClient(settings.oidc_jwks_url, cache_keys=True)
        elif settings.jwt_secret in ("", "change-me-in-production"):
            import warnings

            warnings.warn("RAG_JWT_SECRET par défaut : à changer avant toute mise en production.", stacklevel=2)

    def verify(self, token: str) -> Principal:
        s = self.settings
        options = {"require": ["sub", "exp"], "verify_aud": s.jwt_audience is not None}
        try:
            if self._jwks_client is not None:
                key = self._jwks_client.get_signing_key_from_jwt(token).key
                claims = jwt.decode(token, key, algorithms=["RS256", "ES256"], audience=s.jwt_audience,
                                    issuer=s.jwt_issuer, options=options)
            else:
                claims = jwt.decode(token, s.jwt_secret, algorithms=["HS256"], audience=s.jwt_audience,
                                    issuer=s.jwt_issuer, options=options)
        except jwt.PyJWTError as exc:
            raise AuthError(f"Jeton invalide : {exc}") from exc
        return Principal(
            user_id=str(claims["sub"]),
            groups=_as_set(claims.get(s.groups_claim)),
            roles=_as_set(claims.get(s.roles_claim)),
        )


def create_dev_token(settings: Settings, sub: str, groups: list[str] | None = None,
                     roles: list[str] | None = None, ttl_s: int = 3600) -> str:
    """Jeton HS256 pour le développement et les tests (en production : l'IdP émet les jetons)."""
    now = int(time.time())
    claims: dict[str, Any] = {
        "sub": sub,
        settings.groups_claim: list(groups or []),
        settings.roles_claim: list(roles or []),
        "iat": now,
        "exp": now + ttl_s,
    }
    if settings.jwt_issuer:
        claims["iss"] = settings.jwt_issuer
    if settings.jwt_audience:
        claims["aud"] = settings.jwt_audience
    return jwt.encode(claims, settings.jwt_secret, algorithm="HS256")
