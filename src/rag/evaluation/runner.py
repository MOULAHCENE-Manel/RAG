"""Exécution d'une évaluation sur un golden dataset et contrôle des seuils de non-régression."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..container import Components
from ..models import Principal
from .metrics import Judge, mrr, percentile, recall_at_k


@dataclass
class EvalCase:
    id: str
    question: str
    user: str
    groups: list[str] = field(default_factory=list)
    expected_doc_ids: list[str] = field(default_factory=list)
    forbidden_doc_ids: list[str] = field(default_factory=list)
    must_abstain: bool = False
    reference_answer: str | None = None
    expected_keywords: list[str] = field(default_factory=list)
    mode: str = "standard"


def load_dataset(path: str | Path) -> list[EvalCase]:
    cases = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("//"):
            cases.append(EvalCase(**json.loads(line)))
    return cases


def run_eval(c: Components, cases: list[EvalCase], judge: Judge, case_delay_s: float = 0.0) -> dict[str, Any]:
    import time

    rows = []
    for i, case in enumerate(cases):
        if case_delay_s and i:
            time.sleep(case_delay_s)  # respect des limites des offres gratuites
        principal = Principal(case.user, frozenset(case.groups))
        engine = c.agent if case.mode == "agentic" else c.pipeline
        retrieval = c.retriever.retrieve(case.question, principal)
        retrieved_docs = list(dict.fromkeys(h.doc_id for h in retrieval.hits))
        answer = engine.ask(case.question, principal)
        cited_docs = [ct.doc_id for ct in answer.citations]
        cited_chunks = c.store.get_chunks([ct.chunk_id for ct in answer.citations])
        contexts = [ch.text for ch, _ in cited_chunks.values()] or [h.text for h in retrieval.hits]

        allowed = c.store.allowed_doc_ids(principal)
        exposed = set(retrieved_docs) | set(cited_docs)
        leaks = sorted((exposed - allowed) | (exposed & set(case.forbidden_doc_ids)))

        row: dict[str, Any] = {
            "id": case.id, "question": case.question, "user": case.user, "answer": answer.answer,
            "abstained": answer.abstained, "must_abstain": case.must_abstain,
            "retrieved_doc_ids": retrieved_docs, "cited_doc_ids": cited_docs,
            "acl_leaks": leaks, "latency_ms": answer.latency_ms, "cost": answer.cost,
            "abstention_correct": answer.abstained == case.must_abstain,
            "abstain_reason": answer.abstain_reason,
            "warnings": answer.warnings,
            "contexts": contexts,
        }
        if not case.must_abstain:
            row["recall_at_k"] = recall_at_k(retrieved_docs, case.expected_doc_ids)
            row["mrr"] = mrr(retrieved_docs, case.expected_doc_ids)
            row["context_relevance"] = judge.context_relevance(case.question, [h.text for h in retrieval.hits])
            if not answer.abstained:
                row["faithfulness"] = judge.faithfulness(answer.answer, contexts)
                row["answer_relevance"] = judge.answer_relevance(case.question, answer.answer)
                row["citation_correct"] = bool(set(cited_docs) & set(case.expected_doc_ids))
            else:
                row["faithfulness"] = row["answer_relevance"] = 0.0
                row["citation_correct"] = False
            if case.expected_keywords:
                low = answer.answer.lower()
                row["keyword_recall"] = sum(k.lower() in low for k in case.expected_keywords) / len(case.expected_keywords)
        rows.append(row)

    answerable = [r for r in rows if not r["must_abstain"]]

    def avg(key: str, subset: list[dict[str, Any]] = answerable) -> float:
        vals = [r[key] for r in subset if key in r]
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    latencies = [r["latency_ms"] for r in rows]
    summary = {
        "cases": len(rows),
        "recall_at_k": avg("recall_at_k"),
        "mrr": avg("mrr"),
        "context_relevance": avg("context_relevance"),
        "faithfulness": avg("faithfulness"),
        "answer_relevance": avg("answer_relevance"),
        "citation_accuracy": round(sum(r.get("citation_correct", False) for r in answerable) / len(answerable), 4)
        if answerable else 0.0,
        "abstention_accuracy": avg("abstention_correct", rows),
        "acl_leaks": sum(len(r["acl_leaks"]) for r in rows),
        "latency_p50_ms": round(percentile(latencies, 50), 1),
        "latency_p95_ms": round(percentile(latencies, 95), 1),
        "avg_cost": round(sum(r["cost"] for r in rows) / len(rows), 6) if rows else 0.0,
    }
    return {"summary": summary, "cases": rows}


def check_thresholds(summary: dict[str, Any], thresholds: dict[str, dict[str, float]]) -> list[str]:
    """thresholds = {"min": {"faithfulness": 0.8, ...}, "max": {"acl_leaks": 0, ...}}"""
    failures = []
    for metric, minimum in thresholds.get("min", {}).items():
        if summary.get(metric, 0.0) < minimum:
            failures.append(f"{metric} = {summary.get(metric)} < {minimum}")
    for metric, maximum in thresholds.get("max", {}).items():
        if summary.get(metric, 0.0) > maximum:
            failures.append(f"{metric} = {summary.get(metric)} > {maximum}")
    return failures


REASONS = {
    "no_context": "aucun document autorisé ne correspond à la question",
    "low_relevance": "documents trouvés jugés pas assez pertinents (seuil RAG_MIN_RELEVANCE)",
    "uncited_answer": "le modèle a répondu sans citer de source (mode strict)",
    "model_abstained": "le modèle a lui-même répondu « je ne sais pas »",
    "llm_error": "erreur du fournisseur LLM (souvent la limite de l'offre gratuite)",
    "blocked_query": "question bloquée par les garde-fous",
}


def write_reports(report: dict[str, Any], out_dir: str | Path, failures: list[str]) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    s = report["summary"]
    lines = ["# Rapport d'évaluation RAG", "", "| Métrique | Valeur |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in s.items()]
    lines += ["", "## Seuils de non-régression", ""]
    lines += [f"- ÉCHEC : {f}" for f in failures] or ["- Tous les seuils sont respectés"]
    lines += ["", "## Détail par cas", "",
              "| Cas | Abstention attendue | Abstention | Raison | Docs cités | Fuites ACL |", "|---|---|---|---|---|---|"]
    for r in report["cases"]:
        lines.append(f"| {r['id']} | {r['must_abstain']} | {r['abstained']} | {r.get('abstain_reason') or ''} | "
                     f"{', '.join(r['cited_doc_ids'])} | {len(r['acl_leaks'])} |")
    wrong = [r for r in report["cases"] if not r["abstention_correct"]]
    if wrong:
        lines += ["", "## Cas en erreur", ""]
        for r in wrong:
            lines.append(f"- **{r['id']}** ({r['user']}) : {r['question']}")
            lines.append(f"  - réponse : {r['answer'][:300]}")
            if r.get("abstain_reason"):
                lines.append(f"  - raison : {REASONS.get(r['abstain_reason'], r['abstain_reason'])}")
            for w in r.get("warnings", []):
                lines.append(f"  - {w}")
    path = out / "eval_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
