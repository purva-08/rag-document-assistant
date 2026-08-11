"""
PDF ingestion pipeline: load -> split -> tag with metadata -> embed & store.

Loads pages with `pypdf` directly (rather than langchain_community's
PyPDFLoader, which as of late 2025 is deprecated in favor of standalone
integration packages - see https://github.com/langchain-ai/langchain-community/issues/674)
and wraps each page as a LangChain Document, so the rest of the pipeline
(splitting, embedding, storing) is unchanged. Splitting uses
RecursiveCharacterTextSplitter, which breaks on paragraph/sentence
boundaries where possible - more coherent chunks for retrieval than a
naive fixed-width split.
"""
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import get_settings
from app.vector_store import add_documents


@dataclass
class IngestResult:
    document_id: str
    filename: str
    num_chunks: int
    num_pages: int


def load_pdf_pages(file_path: str) -> List[Document]:
    """Load a PDF into one LangChain Document per page (0-indexed 'page' metadata)."""
    reader = PdfReader(file_path)
    return [
        Document(
            page_content=page.extract_text() or "",
            metadata={"source": file_path, "page": i, "total_pages": len(reader.pages)},
        )
        for i, page in enumerate(reader.pages)
    ]


def split_into_chunks(pages: List[Document]) -> List[Document]:
    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(pages)


def ingest_pdf(file_path: str, filename: str) -> IngestResult:
    """
    Full ingestion pipeline for a single PDF file already saved to disk.

    Returns an IngestResult with a freshly generated document_id that
    callers should use for future filtering/deletion.
    """
    document_id = str(uuid.uuid4())

    pages = load_pdf_pages(file_path)
    num_pages = len(pages)

    chunks = split_into_chunks(pages)
    for chunk in chunks:
        # PyPDFLoader's "page" metadata is 0-indexed; store a human-friendly 1-indexed page too.
        raw_page = chunk.metadata.get("page", 0)
        chunk.metadata.update(
            {
                "document_id": document_id,
                "filename": filename,
                "page": int(raw_page) + 1,
            }
        )

    add_documents(chunks)

    return IngestResult(
        document_id=document_id,
        filename=filename,
        num_chunks=len(chunks),
        num_pages=num_pages,
    )


def save_upload(file_bytes: bytes, filename: str) -> str:
    """Persist an uploaded file's bytes to UPLOAD_DIR and return the path."""
    settings = get_settings()
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)

    safe_name = f"{uuid.uuid4().hex}_{filename}"
    dest = upload_dir / safe_name
    dest.write_bytes(file_bytes)
    return str(dest)
