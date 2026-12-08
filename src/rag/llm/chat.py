"""Modèles de langage conversationnels (API compatible OpenAI : Mistral, Azure OpenAI, vLLM...)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import httpx

from ..config import Settings
from .http import auth_headers, post_json, provider_endpoint


@dataclass
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int
    model: str


class ChatLLM(Protocol):
    model: str

    def chat(self, messages: list[dict[str, str]], temperature: float | None = None,
             max_tokens: int | None = None) -> LLMResult: ...


class OpenAICompatibleChat:
    def __init__(self, provider: str, model: str, base_url: str | None, api_key: str | None,
                 api_version: str = "2024-10-21", timeout_s: float = 60.0,
                 temperature: float = 0.0, max_tokens: int = 800, reasoning_effort: str | None = None) -> None:
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.url, headers, azure = provider_endpoint(provider, base_url, model, "chat/completions", api_version)
        self.headers = headers | auth_headers(api_key, azure)
        self.client = httpx.Client(timeout=timeout_s)

    def chat(self, messages: list[dict[str, str]], temperature: float | None = None,
             max_tokens: int | None = None) -> LLMResult:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.max_tokens,
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        data = post_json(self.client, self.url, payload, self.headers)
        usage = data.get("usage") or {}
        choice = data["choices"][0]
        text = (choice["message"].get("content") or "").strip()
        if not text and choice.get("finish_reason") == "length":
            raise RuntimeError(
                "Réponse vide : le budget de tokens a été consommé (souvent par le raisonnement interne du "
                "modèle). Augmentez RAG_LLM_MAX_TOKENS (ex. 2000) ou baissez RAG_LLM_REASONING_EFFORT "
                "(low pour gpt-oss sur Groq, none pour Gemini 2.5)."
            )
        return LLMResult(
            text=text,
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            model=data.get("model", self.model),
        )


def build_chat_llm(settings: Settings) -> ChatLLM | None:
    """None = mode extractif hors-ligne (aucun LLM génératif)."""
    if settings.llm_provider == "extractive":
        return None
    return OpenAICompatibleChat(
        settings.llm_provider, settings.llm_model, settings.llm_base_url, settings.llm_api_key,
        settings.azure_api_version, settings.http_timeout_s, settings.llm_temperature, settings.llm_max_tokens,
        settings.llm_reasoning_effort,
    )
