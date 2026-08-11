from app import document_registry


def test_register_list_get_remove_document(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path))

    info = document_registry.register_document(
        document_id="doc-1", filename="handbook.pdf", num_chunks=5, num_pages=2
    )
    assert info.document_id == "doc-1"
    assert info.filename == "handbook.pdf"

    docs = document_registry.list_documents()
    assert len(docs) == 1
    assert docs[0].document_id == "doc-1"

    fetched = document_registry.get_document("doc-1")
    assert fetched is not None
    assert fetched.num_chunks == 5

    assert document_registry.get_document("does-not-exist") is None

    removed = document_registry.remove_document("doc-1")
    assert removed is True
    assert document_registry.get_document("doc-1") is None
    assert document_registry.remove_document("doc-1") is False


def test_registry_persists_across_calls_via_json_file(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path))

    document_registry.register_document("a", "a.pdf", num_chunks=1, num_pages=1)
    document_registry.register_document("b", "b.pdf", num_chunks=2, num_pages=1)

    registry_file = tmp_path / "document_registry.json"
    assert registry_file.exists()

    docs = document_registry.list_documents()
    assert {d.document_id for d in docs} == {"a", "b"}
