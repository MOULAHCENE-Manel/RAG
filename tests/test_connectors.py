import httpx

from rag.ingestion.connectors import ConfluenceConnector, SharePointConnector


def _mock(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_confluence_restrictions_become_acl():
    page = {"id": "42", "title": "Process paie", "body": {"storage": {"value": "<p>Paie le 28.</p>"}},
            "version": {"number": 3}, "_links": {"webui": "/spaces/RH/pages/42"},
            "restrictions": {"read": {"restrictions": {"group": {"results": [{"name": "rh"}]},
                                                       "user": {"results": []}}}}}
    open_page = {**page, "id": "43", "restrictions": {}}

    def handler(req):
        return httpx.Response(200, json={"results": [page, open_page], "size": 2})

    conn = ConfluenceConnector("https://x.atlassian.net", "e", "t", "RH", space_groups=["employes"],
                               client=_mock(handler))
    docs = list(conn.iter_documents())
    assert docs[0].allowed_groups == ["rh"] and docs[0].pages[0][1] == "Paie le 28."
    assert docs[1].allowed_groups == ["employes"]
    assert docs[0].uri == "https://x.atlassian.net/wiki/spaces/RH/pages/42"


def test_sharepoint_permissions_mapping():
    users, groups = SharePointConnector.permissions_to_acl([
        {"grantedToV2": {"group": {"id": "g-rh"}}},
        {"grantedToIdentitiesV2": [{"user": {"id": "u-1"}}, {"siteGroup": {"id": "7"}}]},
        {"link": {"scope": "organization"}},
    ])
    assert users == ["u-1"]
    assert groups == ["*", "g-rh", "sp-sitegroup:7"]
