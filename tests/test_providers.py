import json

import httpx
import pytest

from rag.config import Settings
from rag.generation.generators import LLMGenerator
from rag.llm.chat import OpenAICompatibleChat
from rag.llm.embeddings import OpenAICompatibleEmbedder, build_embedder
from rag.llm.http import ProviderError, post_json, provider_endpoint


def _mock(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_free_providers_default_urls():
    assert provider_endpoint("ollama", None, "qwen2.5:7b", "chat/completions", "")[0] == \
        "http://localhost:11434/v1/chat/completions"
    assert provider_endpoint("groq", None, "m", "chat/completions", "")[0] == \
        "https://api.groq.com/openai/v1/chat/completions"


def test_gemini_endpoints():
    assert provider_endpoint("gemini", None, "gemini-2.5-flash", "chat/completions", "")[0] == \
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    assert provider_endpoint("gemini", None, "gemini-embedding-001", "embeddings", "")[0] == \
        "https://generativelanguage.googleapis.com/v1beta/openai/embeddings"


def test_mistral_chat_wire_format():
    seen = []

    def handler(req):
        seen.append(req)
        return httpx.Response(200, json={"model": "mistral-small-latest",
                                         "choices": [{"message": {"content": "Réponse [1]"}}],
                                         "usage": {"prompt_tokens": 120, "completion_tokens": 8}})

    llm = OpenAICompatibleChat("mistral", "mistral-small-latest", None, "cle")
    llm.client = _mock(handler)
    res = llm.chat([{"role": "user", "content": "q"}])
    assert res.text == "Réponse [1]" and res.input_tokens == 120
    assert str(seen[0].url) == "https://api.mistral.ai/v1/chat/completions"
    assert seen[0].headers["authorization"] == "Bearer cle"


def test_azure_embeddings_wire_format_and_retry():
    calls = []

    def handler(req):
        calls.append(req)
        if len(calls) == 1:
            return httpx.Response(429, headers={"retry-after": "0"})
        body = json.loads(req.content)
        return httpx.Response(200, json={"data": [{"index": i, "embedding": [1.0, 0.0]}
                                                  for i in range(len(body["input"]))]})

    emb = OpenAICompatibleEmbedder("azure_openai", "embed-deploy", "https://res.openai.azure.com", "cle")
    emb.client = _mock(handler)
    assert emb.embed_documents(["a", "b"]).shape == (2, 2)
    assert len(calls) == 2
    assert calls[1].url.path == "/openai/deployments/embed-deploy/embeddings"
    assert calls[1].headers["api-key"] == "cle"


def test_groq_key_never_sent_to_gemini_embeddings():
    s = Settings(llm_provider="groq", llm_api_key="gsk_groq", embedding_provider="gemini",
                 embedding_model="gemini-embedding-001", _env_file=None)
    assert "Authorization" not in build_embedder(s).inner.headers
    s = s.model_copy(update={"embedding_api_key": "AIza_gemini"})
    emb = build_embedder(s).inner
    assert emb.headers["Authorization"] == "Bearer AIza_gemini"
    assert emb.url.startswith("https://generativelanguage.googleapis.com/")


def test_reasoning_effort_and_empty_answer_error():
    sent = []

    def handler(req):
        sent.append(json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"finish_reason": "length", "message": {"content": None}}]})

    llm = OpenAICompatibleChat("gemini", "gemini-2.5-flash", None, "k", reasoning_effort="none")
    llm.client = _mock(handler)
    with pytest.raises(RuntimeError, match="RAG_LLM_MAX_TOKENS"):
        llm.chat([{"role": "user", "content": "q"}])
    assert sent[0]["reasoning_effort"] == "none"


def test_provider_errors_are_explained(components, carla_rh, monkeypatch):
    def handler(req):
        return httpx.Response(400, json={"error": {"message": "The model `llama-x` has been decommissioned"}})

    client = _mock(handler)
    with pytest.raises(ProviderError, match="nom de modèle inconnu"):
        post_json(client, "https://api.groq.com/openai/v1/chat/completions", {}, {})

    llm = OpenAICompatibleChat("groq", "llama-x", None, "gsk_secret_key_123456")
    llm.client = client
    monkeypatch.setattr(components.pipeline, "generator", LLMGenerator(llm))
    ans = components.pipeline.ask("Quel est le salaire d'un ingénieur confirmé ?", carla_rh)
    assert "decommissioned" in ans.warnings[0] and "nom de modèle" in ans.warnings[0]
    assert "gsk_secret" not in ans.warnings[0]


def test_unreachable_ollama_is_explained():
    def handler(req):
        raise httpx.ConnectError("refused")

    client = _mock(handler)
    with pytest.raises(ProviderError, match="Ollama n'est pas lancé"):
        post_json(client, "http://localhost:11434/v1/chat/completions", {}, {}, retries=0)
