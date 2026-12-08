"""Évaluation avec RAGAS (https://docs.ragas.io), la méthode de référence pour les RAG.

Métriques calculées (un LLM « juge » note chaque réponse) :
- faithfulness (fidélité au contexte) : part des affirmations de la réponse justifiées par les extraits ;
- answer_relevancy (pertinence de la réponse) : la réponse traite-t-elle la question posée ?
- nv_context_relevance (pertinence du contexte) : les extraits récupérés sont-ils utiles ?
- llm_context_precision_with_reference : les extraits utiles sont-ils bien classés en tête ?
- context_recall : le contexte contient-il tout ce que dit la réponse de référence ?

Le juge peut être gratuit : Ollama en local (par défaut), ou les offres gratuites Groq / Mistral.
Installation : pip install -e ".[ragas]"
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from ..config import Settings
from ..llm.embeddings import Embedder
from ..llm.http import DEFAULT_BASE_URLS
from .runner import EvalCase

DEFAULT_JUDGE_MODELS = {"ollama": "qwen2.5:7b", "groq": "llama-3.3-70b-versatile", "gemini": "gemini-2.5-flash",
                        "mistral": "mistral-small-latest", "openai": "gpt-4o-mini"}


def judge_config(settings: Settings) -> dict[str, Any]:
    """Juge = configuration dédiée, sinon le LLM principal, sinon Ollama local."""
    provider = settings.judge_provider
    if provider is None:
        provider = settings.llm_provider if settings.llm_provider != "extractive" else "ollama"
    same_as_main = provider == settings.llm_provider
    model = settings.judge_model or (settings.llm_model if same_as_main else DEFAULT_JUDGE_MODELS.get(provider))
    base_url = settings.judge_base_url or (settings.llm_base_url if same_as_main else None)
    api_key = settings.judge_api_key or (settings.llm_api_key if same_as_main else None)
    return {"provider": provider, "model": model, "base_url": base_url, "api_key": api_key}


def build_judge_llm(settings: Settings):
    cfg = judge_config(settings)
    if cfg["provider"] == "azure_openai":
        from langchain_openai import AzureChatOpenAI

        chat = AzureChatOpenAI(azure_endpoint=cfg["base_url"], azure_deployment=cfg["model"],
                               api_version=settings.azure_api_version, api_key=cfg["api_key"], temperature=0)
    else:
        from langchain_openai import ChatOpenAI

        extra = {}
        if settings.llm_reasoning_effort and cfg["provider"] == settings.llm_provider:
            extra["reasoning_effort"] = settings.llm_reasoning_effort
        chat = ChatOpenAI(model=cfg["model"], base_url=cfg["base_url"] or DEFAULT_BASE_URLS[cfg["provider"]],
                          api_key=cfg["api_key"] or "aucune-cle", temperature=0,
                          timeout=settings.http_timeout_s, max_retries=6, **extra)
    from ragas.llms import LangchainLLMWrapper

    return LangchainLLMWrapper(chat), cfg


def wrap_embedder(embedder: Embedder):
    """Réutilise les embeddings du projet (Ollama, Mistral, hash...) pour RAGAS."""
    from langchain_core.embeddings import Embeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper

    class _Adapter(Embeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return embedder.embed_documents(texts).tolist()

        def embed_query(self, text: str) -> list[float]:
            return embedder.embed_query(text).tolist()

    return LangchainEmbeddingsWrapper(_Adapter())


def build_samples(report: dict[str, Any], cases: list[EvalCase]) -> list[dict[str, Any]]:
    """Échantillons RAGAS : uniquement les questions auxquelles le système a répondu.

    Les abstentions et les cas « doit s'abstenir » sont mesurés par nos propres métriques
    (abstention_accuracy, acl_leaks) : RAGAS n'a pas de métrique pour eux."""
    by_id = {c.id: c for c in cases}
    samples = []
    for row in report["cases"]:
        case = by_id[row["id"]]
        if case.must_abstain or row["abstained"] or not row.get("contexts"):
            continue
        sample = {"user_input": row["question"], "response": row["answer"],
                  "retrieved_contexts": row["contexts"]}
        if case.reference_answer:
            sample["reference"] = case.reference_answer
        samples.append(sample)
    return samples


def _mean(values: list[Any]) -> float | None:
    clean = [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return round(sum(clean) / len(clean), 4) if clean else None


def run_ragas(report: dict[str, Any], cases: list[EvalCase], settings: Settings, embedder: Embedder,
              out_dir: str | Path, max_workers: int = 2) -> dict[str, Any]:
    try:
        from ragas import EvaluationDataset, RunConfig, evaluate
        from ragas.metrics import (
            ContextRelevance,
            Faithfulness,
            LLMContextPrecisionWithReference,
            LLMContextRecall,
            ResponseRelevancy,
        )
    except ImportError as exc:
        raise SystemExit('RAGAS n\'est pas installé : pip install -e ".[ragas]"') from exc

    samples = build_samples(report, cases)
    if not samples:
        raise SystemExit("Aucune réponse à évaluer avec RAGAS (toutes les questions ont abouti à une abstention).")
    llm, cfg = build_judge_llm(settings)
    if type(getattr(embedder, "inner", embedder)).__name__ == "HashEmbedder":
        print("Attention : embeddings 'hash' (non sémantiques) : le score answer_relevancy de RAGAS sera sous-estimé. "
              "Utilisez RAG_EMBEDDING_PROVIDER=ollama (bge-m3) pour une mesure fiable.")
    with_ref = [s for s in samples if "reference" in s]

    # strictness=1 : une seule question générée par réponse (les petits modèles locaux
    # ne gèrent pas toujours plusieurs complétions par appel).
    metrics = [Faithfulness(), ResponseRelevancy(strictness=1), ContextRelevance()]
    results: dict[str, list[Any]] = {}
    per_sample: list[dict[str, Any]] = [dict(s) for s in samples]

    def _run(dataset_rows: list[dict[str, Any]], metric_list: list[Any]) -> Any:
        # Client neuf à chaque passe : un client asynchrone ne survit pas à la boucle précédente.
        fresh_llm, _ = build_judge_llm(settings)
        return evaluate(
            EvaluationDataset.from_list(dataset_rows), metrics=metric_list, llm=fresh_llm,
            embeddings=wrap_embedder(embedder),
            run_config=RunConfig(timeout=max(300, int(settings.http_timeout_s)), max_workers=max_workers),
            show_progress=True, raise_exceptions=False,
        )

    base = _run([{k: v for k, v in s.items() if k != "reference"} for s in samples], metrics)
    df = base.to_pandas()
    for col in df.columns:
        if col in ("user_input", "response", "retrieved_contexts", "reference"):
            continue
        results[col] = df[col].tolist()
        for i, v in enumerate(df[col].tolist()):
            per_sample[i][col] = None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), 4)

    if with_ref:  # métriques qui exigent une réponse de référence
        ref = _run(with_ref, [LLMContextPrecisionWithReference(), LLMContextRecall()]).to_pandas()
        index_of = {id(s): i for i, s in enumerate(samples)}
        positions = [index_of[id(s)] for s in with_ref]
        for col in ref.columns:
            if col in ("user_input", "response", "retrieved_contexts", "reference"):
                continue
            results[col] = ref[col].tolist()
            for pos, v in zip(positions, ref[col].tolist(), strict=True):
                per_sample[pos][col] = None if v is None or (isinstance(v, float) and math.isnan(v)) \
                    else round(float(v), 4)

    summary = {metric: _mean(vals) for metric, vals in results.items()}
    failed = sum(1 for vals in results.values() for v in vals if v is None or (isinstance(v, float) and math.isnan(v)))
    out = {"judge": {k: v for k, v in cfg.items() if k != "api_key"}, "samples": len(samples),
           "failed_scores": failed, "summary": summary, "per_sample": per_sample}
    _write(out, Path(out_dir))
    return out


def _write(out: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ragas_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    labels = {
        "faithfulness": "Fidélité au contexte (faithfulness)",
        "answer_relevancy": "Pertinence de la réponse (answer relevancy)",
        "nv_context_relevance": "Pertinence du contexte (context relevance)",
        "llm_context_precision_with_reference": "Précision du contexte (context precision)",
        "context_recall": "Rappel du contexte (context recall)",
    }
    judge = out["judge"]
    lines = ["# Évaluation RAGAS", "", f"Juge : `{judge['provider']}` / `{judge['model']}` — "
             f"{out['samples']} réponses évaluées, {out['failed_scores']} score(s) non calculé(s)", "",
             "| Métrique | Score moyen (0 à 1) |", "|---|---|"]
    lines += [f"| {labels.get(k, k)} | {v} |" for k, v in out["summary"].items()]
    lines += ["", "## Détail", "", "| Question | " + " | ".join(out["summary"]) + " |",
              "|---|" + "---|" * len(out["summary"])]
    for s in out["per_sample"]:
        lines.append(f"| {s['user_input']} | " + " | ".join(str(s.get(k)) for k in out["summary"]) + " |")
    (out_dir / "ragas_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
