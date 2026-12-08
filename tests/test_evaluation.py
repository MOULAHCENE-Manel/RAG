import json
from pathlib import Path

from rag.evaluation.metrics import HeuristicJudge, mrr, recall_at_k
from rag.evaluation.runner import check_thresholds, load_dataset, run_eval
from rag.retrieval.hybrid import reciprocal_rank_fusion
from rag.security.audit import AuditLog
from rag.storage import Store

ROOT = Path(__file__).resolve().parents[1]


def test_audit_chain_detects_tampering():
    store = Store(":memory:")
    audit = AuditLog(store)
    for i in range(5):
        audit.log("alice", "query", None, n=i)
    assert audit.verify() == {"valid": True, "entries": 5, "broken_at": None}
    store._conn.execute("UPDATE audit_log SET actor = 'mallory' WHERE id = 3")
    assert audit.verify()["broken_at"] == 3


def test_rrf():
    fused = reciprocal_rank_fusion([[("a", 9), ("b", 5)], [("b", 0.9), ("c", 0.5)]], [1.0, 1.0])
    assert fused[0][0] == "b"


def test_retrieval_metrics():
    assert recall_at_k(["a", "b"], ["b", "c"]) == 0.5
    assert mrr(["x", "b"], ["b"]) == 0.5


def test_golden_dataset_meets_regression_thresholds(components):
    cases = load_dataset(ROOT / "eval" / "golden.jsonl")
    report = run_eval(components, cases, HeuristicJudge(components.embedder))
    thresholds = json.loads((ROOT / "eval" / "thresholds.json").read_text())
    assert report["summary"]["acl_leaks"] == 0
    assert check_thresholds(report["summary"], thresholds) == []
