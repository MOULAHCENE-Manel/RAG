import io

import pytest
from fastapi.testclient import TestClient

from rag.api import create_app
from rag.security.auth import create_dev_token


@pytest.fixture
def client(components):
    return TestClient(create_app(components))


def auth(settings, sub, groups=(), roles=()):
    return {"Authorization": f"Bearer {create_dev_token(settings, sub, list(groups), list(roles))}"}


def test_requires_authentication(client):
    assert client.post("/query", json={"question": "congés"}).status_code == 401
    r = client.post("/query", json={"question": "congés"}, headers={"Authorization": "Bearer faux"})
    assert r.status_code == 401


def test_expired_token_rejected(client, settings):
    token = create_dev_token(settings, "alice", ["commercial"], ttl_s=-10)
    r = client.post("/query", json={"question": "congés"}, headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 401


def test_query_returns_clickable_authorized_citations(client, settings):
    h = auth(settings, "alice", ["commercial"])
    r = client.post("/query", json={"question": "Combien de jours de télétravail par semaine ?"}, headers=h)
    assert r.status_code == 200
    body = r.json()
    assert not body["abstained"] and body["ai_generated"] is True
    assert body["citations"]
    for cit in body["citations"]:
        assert cit["uri"]
        assert client.get(f"/documents/{cit['doc_id']}", headers=h).status_code == 200


def test_document_endpoint_hides_unauthorized_documents(client, settings):
    h = auth(settings, "alice", ["commercial"])
    assert client.get("/documents/fs:rh/grille_salaires_2026.md", headers=h).status_code == 404


def test_agentic_mode(client, settings):
    h = auth(settings, "alice", ["commercial"])
    r = client.post("/query", headers=h, json={
        "question": "Combien de jours de télétravail par semaine et quel délai pour poser des congés ?",
        "mode": "agentic"})
    body = r.json()
    assert body["mode"] == "agentic" and body["agent_steps"][0]["step"] == "plan"
    assert len({c["doc_id"] for c in body["citations"]}) == 2


def test_feedback_only_on_own_trace(client, settings):
    alice, bob = auth(settings, "alice", ["commercial"]), auth(settings, "bob", ["it"])
    trace_id = client.post("/query", json={"question": "Délai pour les congés payés ?"}, headers=alice).json()["trace_id"]
    assert client.post("/feedback", json={"trace_id": trace_id, "rating": "down"}, headers=bob).status_code == 404
    assert client.post("/feedback", json={"trace_id": trace_id, "rating": "up"}, headers=alice).status_code == 200


def test_rbac_on_admin_endpoints(client, settings):
    user = auth(settings, "alice", ["commercial"])
    assert client.get("/admin/documents", headers=user).status_code == 403
    assert client.delete("/admin/documents/fs:public/guide_conges.md", headers=user).status_code == 403
    assert client.get("/admin/traces", headers=user).status_code == 403


def test_upload_and_delete(client, settings):
    ing = auth(settings, "ops", roles=["ingestor"])
    files = {"file": ("cantine.md", io.BytesIO("# Cantine\n\nLa cantine ouvre à 11h30.".encode()), "text/markdown")}
    r = client.post("/admin/documents", headers=ing, files=files, data={"groups": "*"})
    assert r.status_code == 201 and r.json()["status"] == "created"
    files = {"file": ("secret.md", io.BytesIO(b"# Secret\n\nsans droits"), "text/markdown")}
    assert client.post("/admin/documents", headers=ing, files=files).status_code == 422
    assert client.delete("/admin/documents/upload:cantine.md", headers=ing).status_code == 200


def test_traces_do_not_leak_content_by_default(client, settings):
    rh = auth(settings, "carla", ["rh"])
    trace_id = client.post("/query", json={"question": "Salaire d'un ingénieur confirmé ?"}, headers=rh).json()["trace_id"]
    trace = client.get(f"/admin/traces/{trace_id}", headers=auth(settings, "admin", roles=["admin"])).json()
    dumped = str(trace)
    assert "52 000" not in dumped and "answer_sha256" in trace
    assert trace["retrieved"] and {"acl_prefilter", "bm25", "vector", "rerank"} <= {s["name"] for s in trace["spans"]}


def test_pii_redacted_in_traces(client, settings):
    h = auth(settings, "alice", ["commercial"])
    trace_id = client.post("/query", json={"question": "Mon email est alice@exemple.fr, congés ?"},
                           headers=h).json()["trace_id"]
    trace = client.get(f"/admin/traces/{trace_id}", headers=auth(settings, "a", roles=["auditor"])).json()
    assert "alice@exemple.fr" not in trace["query_redacted"]


def test_gdpr_user_erasure_and_audit(client, settings):
    h = auth(settings, "alice", ["commercial"])
    client.post("/query", json={"question": "congés payés délai"}, headers=h)
    dpo = auth(settings, "dpo1", roles=["dpo"])
    r = client.delete("/admin/privacy/users/alice", headers=dpo)
    assert r.json()["deleted"]["traces"] >= 1
    auditor = auth(settings, "aud", roles=["auditor"])
    assert client.get("/admin/audit/verify", headers=auditor).json()["valid"] is True
    actions = {e["action"] for e in client.get("/admin/audit", headers=auditor).json()}
    assert {"query", "privacy.user_erased", "document.created"} <= actions


def test_metrics(client, settings):
    h = auth(settings, "alice", ["commercial"])
    client.post("/query", json={"question": "congés payés délai"}, headers=h)
    m = client.get("/admin/metrics", headers=auth(settings, "admin", roles=["admin"])).json()
    assert m["queries"] >= 1 and m["documents"] >= 8
