from fastapi.testclient import TestClient

from app import document_registry
from app import main as main_module
from app.ingestion import IngestResult
from app.main import app
from app.models import SourceCitation
from app.rag_chain import RagAnswer

client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "gemini_model" in body


def test_upload_rejects_non_pdf():
    files = {"file": ("notes.txt", b"hello", "text/plain")}
    resp = client.post("/documents/upload", files=files)
    assert resp.status_code == 400


def test_upload_document_success(monkeypatch, tmp_path):
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path))

    fake_result = IngestResult(document_id="abc123", filename="handbook.pdf", num_chunks=7, num_pages=2)
    monkeypatch.setattr(main_module, "ingest_pdf", lambda path, filename: fake_result)
    monkeypatch.setattr(main_module, "save_upload", lambda file_bytes, filename: "/tmp/fake-path.pdf")

    files = {"file": ("handbook.pdf", b"%PDF-1.4 fake content", "application/pdf")}
    resp = client.post("/documents/upload", files=files)

    assert resp.status_code == 200
    data = resp.json()
    assert data["document_id"] == "abc123"
    assert data["num_chunks"] == 7
    assert data["num_pages"] == 2


def test_upload_rejects_empty_file():
    files = {"file": ("empty.pdf", b"", "application/pdf")}
    resp = client.post("/documents/upload", files=files)
    assert resp.status_code == 400


def test_list_query_and_delete_document(monkeypatch, tmp_path):
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path))
    document_registry.register_document("doc-xyz", "policy.pdf", num_chunks=3, num_pages=1)

    # List
    resp = client.get("/documents")
    assert resp.status_code == 200
    assert any(d["document_id"] == "doc-xyz" for d in resp.json())

    # Query scoped to that document, with the LLM/retrieval call mocked out
    fake_answer = RagAnswer(
        question="How many vacation days?",
        answer="Employees get 20 vacation days per year [1].",
        sources=[
            SourceCitation(
                citation_id=1,
                document_id="doc-xyz",
                filename="policy.pdf",
                page=3,
                snippet="Full-time employees accrue 20 vacation days...",
            )
        ],
    )
    monkeypatch.setattr(
        main_module, "answer_question",
        lambda question, document_id=None, k=None: fake_answer,
    )

    resp = client.post("/query", json={"question": "How many vacation days?", "document_id": "doc-xyz"})
    assert resp.status_code == 200
    data = resp.json()
    assert "20 vacation days" in data["answer"]
    assert data["sources"][0]["filename"] == "policy.pdf"

    # Delete
    monkeypatch.setattr(main_module, "delete_document_vectors", lambda document_id: None)
    resp = client.delete("/documents/doc-xyz")
    assert resp.status_code == 200

    resp = client.delete("/documents/doc-xyz")
    assert resp.status_code == 404


def test_query_unknown_document_returns_404(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path))
    resp = client.post("/query", json={"question": "test", "document_id": "does-not-exist"})
    assert resp.status_code == 404


def test_query_missing_question_is_rejected():
    resp = client.post("/query", json={"question": ""})
    assert resp.status_code == 422
