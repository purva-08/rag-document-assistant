"""Pydantic request/response models for the FastAPI layer."""
from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field


class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    num_chunks: int
    num_pages: int
    uploaded_at: datetime


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    num_chunks: int
    num_pages: int
    message: str = "Document ingested successfully."


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Natural-language question about the document(s).")
    document_id: Optional[str] = Field(
        default=None, description="Restrict retrieval to a single document. Omit to search all uploaded documents."
    )
    k: Optional[int] = Field(default=None, ge=1, le=20, description="Number of chunks to retrieve. Defaults to RETRIEVAL_K.")


class SourceCitation(BaseModel):
    citation_id: int
    document_id: str
    filename: str
    page: int
    snippet: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[SourceCitation]


class DeleteResponse(BaseModel):
    document_id: str
    message: str
