import pytest
from fastapi.testclient import TestClient

from rag.api import create_app


def test_dev_ui_disabled_by_default(components):
    client = TestClient(create_app(components))
    assert client.get("/").status_code == 404
    assert client.post("/dev/token", json={"user": "x"}).status_code == 404


def test_dev_ui_serves_assistant_and_dashboard(components):
    components.settings.dev_ui = True
    with pytest.warns(UserWarning):
        client = TestClient(create_app(components))
    page = client.get("/").text
    assert "Assistant" in page and "Observabilité" in page
    token = client.post("/dev/token", json={"user": "carla", "groups": ["rh"]}).json()["token"]
    r = client.post("/query", json={"question": "Salaire d'un ingénieur confirmé ?"},
                    headers={"Authorization": f"Bearer {token}"})
    assert "52 000" in r.json()["answer"]

    auditor = client.post("/dev/token", json={"user": "obs", "roles": ["auditor"]}).json()["token"]
    h = {"Authorization": f"Bearer {auditor}"}
    traces = client.get("/admin/traces", headers=h).json()
    assert traces[0]["id"] == r.json()["trace_id"]
    detail = client.get(f"/admin/traces/{traces[0]['id']}", headers=h).json()
    assert [s["name"] for s in detail["spans"]][:2] == ["acl_prefilter", "bm25"]


def test_dev_ui_refused_outside_hs256(components):
    components.settings.dev_ui = True
    components.settings.auth_mode = "oidc"
    with pytest.raises(ValueError):
        create_app(components)
