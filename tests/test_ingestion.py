from pathlib import Path

from langchain_core.documents import Document

from app import ingestion as ingestion_module
from app.ingestion import ingest_pdf, save_upload, split_into_chunks


def test_split_into_chunks_splits_long_text_into_multiple_chunks():
    long_text = "Sentence one. Sentence two. " * 200
    pages = [Document(page_content=long_text, metadata={"page": 0, "source": "test.pdf"})]

    chunks = split_into_chunks(pages)

    assert len(chunks) > 1
    assert all(chunk.page_content.strip() for chunk in chunks)


def test_split_into_chunks_keeps_short_text_as_single_chunk():
    pages = [Document(page_content="A short document.", metadata={"page": 0})]

    chunks = split_into_chunks(pages)

    assert len(chunks) == 1
    assert chunks[0].page_content == "A short document."


def test_save_upload_writes_file_to_disk(tmp_path, monkeypatch):
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path))

    path = save_upload(b"hello world", "notes.pdf")

    assert Path(path).exists()
    assert Path(path).read_bytes() == b"hello world"
    assert Path(path).parent == tmp_path


def test_ingest_pdf_chunks_and_tags_metadata(tmp_path, monkeypatch):
    reportlab_canvas = pytest_importorskip_reportlab()
    pdf_path = tmp_path / "sample.pdf"
    c = reportlab_canvas.Canvas(str(pdf_path))
    c.drawString(100, 750, "Employees get 20 vacation days per year.")
    c.showPage()
    c.drawString(100, 750, "Employees may work remotely up to 3 days per week.")
    c.showPage()
    c.save()

    captured = {}

    def fake_add_documents(chunks):
        captured["chunks"] = chunks
        return [f"id-{i}" for i in range(len(chunks))]

    monkeypatch.setattr(ingestion_module, "add_documents", fake_add_documents)

    result = ingest_pdf(str(pdf_path), "sample.pdf")

    assert result.num_pages == 2
    assert result.num_chunks >= 1
    assert "chunks" in captured

    for chunk in captured["chunks"]:
        assert chunk.metadata["document_id"] == result.document_id
        assert chunk.metadata["filename"] == "sample.pdf"
        assert chunk.metadata["page"] >= 1  # 1-indexed, not PyPDFLoader's raw 0-index


def pytest_importorskip_reportlab():
    import pytest as _pytest
    return _pytest.importorskip("reportlab.pdfgen.canvas")
