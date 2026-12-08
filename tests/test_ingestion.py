import docx

from rag.ingestion.chunking import chunk_text
from rag.ingestion.connectors import FilesystemConnector
from rag.ingestion.loaders import load_file
from rag.models import Principal, SourceDocument


def _doc(text="Le parking du siège ouvre à 7 heures.", groups=("*",), doc_id="t:parking"):
    return SourceDocument(id=doc_id, source="t", title="Parking", pages=[(None, text)], allowed_groups=list(groups))


def test_chunking_respects_size_and_overlap():
    text = "\n\n".join(f"Paragraphe numéro {i} avec quelques mots." for i in range(60))
    chunks = chunk_text(text, size=500, overlap=100)
    assert len(chunks) > 5
    assert all(len(c) <= 500 for c in chunks)
    assert chunks[1].split("\n")[0] in chunks[0]  # chevauchement
    long = "phrase " * 400
    assert all(len(c) <= 500 for c in chunk_text(long, size=500, overlap=100))


def test_incremental_ingestion(components):
    ing = components.ingestor
    assert ing.ingest(_doc()).status == "created"
    assert ing.ingest(_doc()).status == "unchanged"
    assert ing.ingest(_doc("Le parking du siège ouvre à 8 heures.")).status == "updated"
    hits = components.retriever.retrieve("heure d'ouverture du parking", Principal("x")).hits
    assert hits and "8 heures" in hits[0].text


def test_acl_change_without_content_change(components):
    ing = components.ingestor
    ing.ingest(_doc())
    assert components.store.can_read(Principal("x"), "t:parking")
    assert ing.ingest(_doc(groups=("rh",))).status == "acl_updated"
    assert not components.store.can_read(Principal("x"), "t:parking")
    hits = components.retriever.retrieve("parking", Principal("x"), top_k=20).hits
    assert "t:parking" not in {h.doc_id for h in hits}


def test_document_without_acl_is_denied_by_default(components):
    res = components.ingestor.ingest(_doc(groups=()))
    assert res.status == "skipped"
    assert components.store.get_document("t:parking") is None


def test_revoked_acl_removes_document(components):
    components.ingestor.ingest(_doc())
    assert components.ingestor.ingest(_doc(groups=())).status == "revoked"
    assert components.store.get_document("t:parking") is None


def test_targeted_deletion_removes_from_index(components):
    doc_id = "fs:public/politique_teletravail.md"
    assert components.ingestor.delete(doc_id, actor="dpo", reason="test")
    hits = components.retriever.retrieve("télétravail jours par semaine", Principal("x"), top_k=20).hits
    assert doc_id not in {h.doc_id for h in hits}
    assert not components.index.chunk_ids_for_docs({doc_id})


def test_sync_propagates_source_deletions(components, tmp_path):
    root = tmp_path / "share"
    root.mkdir()
    (root / "_acl.json").write_text('{"groups": ["*"]}')
    (root / "a.md").write_text("# A\n\nContenu du document A sur les badges d'accès.")
    (root / "b.md").write_text("# B\n\nContenu du document B sur la cantine.")
    conn = FilesystemConnector(root, source_name="share")
    assert components.ingestor.sync(conn).summary()["created"] == 2
    (root / "b.md").unlink()
    report = components.ingestor.sync(conn)
    assert report.deleted == ["share:b.md"]
    assert report.summary()["unchanged"] == 1


def test_loaders(tmp_path):
    d = docx.Document()
    d.add_paragraph("Procédure de sauvegarde quotidienne.")
    d.save(tmp_path / "proc.docx")
    title, pages, meta = load_file(tmp_path / "proc.docx")
    assert "sauvegarde" in pages[0][1] and meta["type"] == "docx"

    from tests.conftest import SAMPLE

    title, pages, meta = load_file(SAMPLE / "public" / "charte_informatique.html")
    assert title == "Charte informatique"
    assert "console.log" not in pages[0][1] and "14 caractères" in pages[0][1]

    title, pages, meta = load_file(SAMPLE / "it" / "alerte_phishing.eml")
    assert "phishing" in title.lower() and meta["type"] == "email"
    assert "Signalez" in pages[0][1]
