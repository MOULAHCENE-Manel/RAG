"""Appels HTTP avec reprise exponentielle sur 429 / 5xx."""

from __future__ import annotations

import time
from typing import Any

import httpx

RETRY_STATUS = {408, 429, 500, 502, 503, 504}


class ProviderError(RuntimeError):
    """Erreur d'un fournisseur LLM / embeddings, avec une explication en français."""

    def __init__(self, message: str, status: int | None = None, detail: str = "") -> None:
        super().__init__(message)
        self.status = status
        self.detail = detail


def _hint(status: int, body: str) -> str:
    low = body.lower()
    if status in (401, 403):
        return "clé d'API absente ou invalide : vérifiez RAG_LLM_API_KEY / RAG_EMBEDDING_API_KEY dans .env"
    if "model" in low and any(w in low for w in ("not found", "does not exist", "decommissioned", "not supported",
                                                  "invalid model", "unknown")):
        return "nom de modèle inconnu ou retiré : vérifiez RAG_LLM_MODEL / RAG_EMBEDDING_MODEL dans .env"
    if status == 404:
        return "adresse ou modèle introuvable : vérifiez le fournisseur et le nom du modèle dans .env"
    if status == 429:
        return "limite de requêtes de l'offre gratuite atteinte : attendez une minute"
    if status == 400:
        return "requête refusée par le fournisseur (souvent un nom de modèle incorrect)"
    return "erreur côté fournisseur : réessayez plus tard"


def _short_body(resp: httpx.Response) -> str:
    try:
        data = resp.json()
        err = data.get("error", data) if isinstance(data, dict) else data
        if isinstance(err, list) and err:
            err = err[0].get("error", err[0]) if isinstance(err[0], dict) else err[0]
        msg = err.get("message", err) if isinstance(err, dict) else err
        return str(msg)[:300]
    except Exception:
        return resp.text[:300]

DEFAULT_BASE_URLS = {
    "ollama": "http://localhost:11434/v1",  # local, gratuit, aucune donnée ne sort du poste
    "groq": "https://api.groq.com/openai/v1",  # offre gratuite (limites de débit), pas d'embeddings
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",  # offre gratuite AI Studio
    "mistral": "https://api.mistral.ai/v1",  # offre gratuite « Experiment »
    "openai": "https://api.openai.com/v1",
}


def post_json(client: httpx.Client, url: str, payload: dict[str, Any], headers: dict[str, str],
              retries: int = 5, backoff_s: float = 2.0) -> dict[str, Any]:
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = client.post(url, json=payload, headers=headers)
            if resp.status_code in RETRY_STATUS and attempt < retries:
                try:
                    delay = float(resp.headers.get("retry-after", ""))
                except ValueError:
                    delay = backoff_s * 2**attempt
                time.sleep(min(max(delay, 0.5), 60))
                continue
            if resp.status_code >= 400:
                body = _short_body(resp)
                raise ProviderError(f"HTTP {resp.status_code} — {_hint(resp.status_code, body)}. "
                                    f"Message du fournisseur : {body}", resp.status_code, body)
            return resp.json()
        except httpx.TransportError as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(backoff_s * 2**attempt)
                continue
            host = httpx.URL(url).host
            local = host in ("localhost", "127.0.0.1")
            hint = ("Ollama n'est pas lancé : ouvrez l'application Ollama (ou `ollama serve`)"
                    if local else "vérifiez votre connexion internet")
            raise ProviderError(f"Impossible de joindre {host} — {hint}. ({type(exc).__name__})") from exc
    raise RuntimeError(f"Échec de l'appel {url}") from last_exc


def provider_endpoint(provider: str, base_url: str | None, model: str, kind: str,
                      api_version: str) -> tuple[str, dict[str, str], bool]:
    """Retourne (url, en-têtes sans clé, azure?) pour un fournisseur compatible OpenAI."""
    if provider == "azure_openai":
        if not base_url:
            raise ValueError("Azure OpenAI : définir l'URL de la ressource (RAG_LLM_BASE_URL / RAG_EMBEDDING_BASE_URL)")
        url = f"{base_url.rstrip('/')}/openai/deployments/{model}/{kind}?api-version={api_version}"
        return url, {}, True
    root = (base_url or DEFAULT_BASE_URLS.get(provider, "")).rstrip("/")
    if not root:
        raise ValueError(f"URL de base manquante pour le fournisseur {provider}")
    return f"{root}/{kind}", {}, False


def auth_headers(api_key: str | None, azure: bool) -> dict[str, str]:
    if not api_key:
        return {}
    return {"api-key": api_key} if azure else {"Authorization": f"Bearer {api_key}"}
