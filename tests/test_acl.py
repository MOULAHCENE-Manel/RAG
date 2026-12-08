"""Le critère éliminatoire : les droits de la source s'appliquent AVANT la recherche."""

from rag.models import Principal

SALARY_DOC = "fs:rh/grille_salaires_2026.md"
QUESTION = "Quel est le salaire d'un ingénieur confirmé ?"


def test_rh_user_gets_salary_grid(components, carla_rh):
    ans = components.pipeline.ask(QUESTION, carla_rh)
    assert not ans.abstained
    assert SALARY_DOC in {c.doc_id for c in ans.citations}
    assert "52 000" in ans.answer


def test_non_rh_user_never_sees_salary_grid(components, alice):
    result = components.retriever.retrieve(QUESTION, alice, top_k=20)
    assert SALARY_DOC not in {h.doc_id for h in result.hits}
    ans = components.pipeline.ask(QUESTION, alice)
    assert ans.abstained
    assert ans.citations == []


def test_admin_role_does_not_bypass_document_acl(components):
    admin = Principal("root", frozenset({"it"}), frozenset({"admin"}))
    result = components.retriever.retrieve(QUESTION, admin, top_k=20)
    assert SALARY_DOC not in {h.doc_id for h in result.hits}


def test_filtering_happens_before_ranking(components, alice, monkeypatch):
    """Les chunks hors droits ne doivent jamais être transmis aux moteurs de recherche."""
    seen_allowed = []
    original_bm25 = components.index.bm25.search
    original_vec = components.index.vectors.search

    def spy_bm25(query, allowed, k):
        seen_allowed.append(set(allowed))
        return original_bm25(query, allowed, k)

    def spy_vec(qvec, allowed, k):
        seen_allowed.append(set(allowed))
        return original_vec(qvec, allowed, k)

    monkeypatch.setattr(components.index.bm25, "search", spy_bm25)
    monkeypatch.setattr(components.index.vectors, "search", spy_vec)
    components.retriever.retrieve(QUESTION, alice)
    forbidden = components.index.chunk_ids_for_docs({SALARY_DOC})
    assert seen_allowed and all(not (allowed & forbidden) for allowed in seen_allowed)


def test_file_level_acl_overrides_folder(components, carla_rh):
    note = "fs:rh/note_direction_restructuration.md"
    doc = components.store.get_document(note)
    assert doc.allowed_groups == ["direction"] and doc.allowed_users == ["ceo"]
    assert not components.store.can_read(carla_rh, note)
    assert components.store.can_read(Principal("ceo"), note)


def test_user_level_grant(components):
    ans = components.pipeline.ask("Quels sites sont concernés par la réorganisation ?", Principal("ceo"))
    assert not ans.abstained
    assert "Lyon" in ans.answer


def test_metadata_filters_are_applied_with_acl(components):
    rh = Principal("carla", frozenset({"rh"}))
    allowed = components.store.allowed_doc_ids(rh, {"folder": "public"})
    assert allowed and all(d.startswith("fs:public/") for d in allowed)
    assert components.store.allowed_doc_ids(rh, {"confidentialite": ["confidentiel"]}) == {SALARY_DOC}


def test_invalid_filter_key_rejected(components, alice):
    import pytest

    with pytest.raises(ValueError):
        components.store.allowed_doc_ids(alice, {"x') OR 1=1 --": "a"})


def test_agentic_mode_respects_acl(components, alice):
    ans = components.agent.ask("Quel est le salaire d'un ingénieur et quel est le budget marketing 2027 ?", alice)
    assert ans.abstained
    assert ans.mode == "agentic"
