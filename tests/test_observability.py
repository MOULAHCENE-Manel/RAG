import pytest

from rag.observability import Tracer, TraceSink, parse_headers


def test_spans_are_timed_relative_to_request_start():
    tracer = Tracer("alice")
    with tracer.span("bm25", hits=3):
        pass
    with tracer.span("generation"):
        pass
    record = tracer.finish()
    first, second = record["spans"]
    assert first["name"] == "bm25" and first["hits"] == 3
    assert 0 <= first["start_ms"] <= second["start_ms"]
    assert record["latency_ms"] >= second["start_ms"] + second["ms"] - 0.01
    assert Tracer.noop().finish()["spans"] == []


def test_query_trace_contains_stages_scores_and_costs(components, carla_rh):
    ans = components.pipeline.ask("Quel est le salaire d'un ingénieur confirmé ?", carla_rh)
    trace = components.store.get_trace(ans.trace_id)
    names = [s["name"] for s in trace["spans"]]
    assert names == ["acl_prefilter", "bm25", "vector", "rerank", "generation"]
    assert trace["retrieved"] and {"bm25", "vector", "rrf"} <= set(trace["retrieved"][0]["scores"])
    assert trace["allowed_documents"] >= 1 and trace["abstained"] is False
    assert "answer" not in trace and "answer_sha256" in trace


def test_abstention_reason_is_recorded(components, alice):
    ans = components.pipeline.ask("Quel est le salaire d'un ingénieur confirmé ?", alice)
    assert ans.abstained
    rows = components.store.list_traces(10, abstained=True)
    assert rows[0]["id"] == ans.trace_id and rows[0]["abstain_reason"] in {"no_context", "low_relevance"}


def test_metrics_aggregate_latency_abstentions_and_feedback(components, alice, carla_rh):
    ok = components.pipeline.ask("Quel est le salaire d'un ingénieur confirmé ?", carla_rh)
    components.pipeline.ask("Quel est le salaire d'un ingénieur confirmé ?", alice)
    components.store.add_feedback(ok.trace_id, "carla", 1, None)
    m = components.store.metrics()
    assert m["queries"] == 2
    assert m["abstention_rate"] == 0.5
    assert m["latency_ms"]["p95"] >= m["latency_ms"]["p50"] > 0
    assert {"bm25", "generation"} <= set(m["stage_avg_ms"])
    assert m["feedback"] == {"up": 1, "down": 0, "satisfaction": 1.0}
    assert m["top_documents"][0][1] >= 1


def test_parse_headers():
    assert parse_headers("Authorization=Basic abc==, X-Org=1") == {"Authorization": "Basic abc==", "X-Org": "1"}
    assert parse_headers(None) == {}


def test_opentelemetry_export(components, carla_rh):
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from rag.observability import OTelExporter

    memory = InMemorySpanExporter()
    components.pipeline.sink = TraceSink(components.store, OTelExporter("test", span_exporter=memory))
    ans = components.pipeline.ask("Quel est le salaire d'un ingénieur confirmé ?", carla_rh)

    spans = {s.name: s for s in memory.get_finished_spans()}
    root = spans["rag.query"]
    assert root.attributes["rag.trace_id"] == ans.trace_id
    assert root.attributes["enduser.id"] != "carla" and len(root.attributes["enduser.id"]) == 16
    assert {"rag.acl_prefilter", "rag.bm25", "rag.vector", "rag.rerank", "rag.generation"} <= set(spans)
    child = spans["rag.bm25"]
    assert child.parent.span_id == root.context.span_id
    assert root.start_time <= child.start_time <= child.end_time <= root.end_time


def test_export_failure_does_not_break_the_request(components, carla_rh):
    class Broken:
        def export(self, record):
            raise RuntimeError("collecteur injoignable")

    components.pipeline.sink = TraceSink(components.store, Broken())
    ans = components.pipeline.ask("Quel est le salaire d'un ingénieur confirmé ?", carla_rh)
    assert not ans.abstained and components.store.get_trace(ans.trace_id) is not None
