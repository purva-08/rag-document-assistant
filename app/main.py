"""
FastAPI layer exposing the RAG pipeline over HTTP.

Endpoints:
    POST   /documents/upload   Upload + ingest a PDF
    GET    /documents          List ingested documents
    DELETE /documents/{id}     Remove a document and its vectors
    POST   /query              Ask a question, get an answer with citations
    GET    /health              Liveness check
"""
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app import document_registry
from app.config import get_settings
from app.ingestion import ingest_pdf, save_upload
from app.models import DeleteResponse, DocumentInfo, QueryRequest, QueryResponse, UploadResponse
from app.rag_chain import answer_question
from app.vector_store import delete_document as delete_document_vectors

app = FastAPI(
    title="RAG Document Assistant",
    description="Upload a PDF, ask questions about it, get answers with source citations.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    settings = get_settings()
    return {
        "status": "ok",
        "gemini_model": settings.gemini_model,
        "embedding_model": settings.gemini_embedding_model,
        "gemini_api_key_configured": bool(settings.gemini_api_key),
    }


@app.post("/documents/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    saved_path = save_upload(file_bytes, file.filename)

    try:
        result = ingest_pdf(saved_path, file.filename)
    except Exception as exc:  # noqa: BLE001 - surface ingestion failures to the caller
        raise HTTPException(status_code=500, detail=f"Failed to ingest PDF: {exc}") from exc

    document_registry.register_document(
        document_id=result.document_id,
        filename=result.filename,
        num_chunks=result.num_chunks,
        num_pages=result.num_pages,
    )

    return UploadResponse(
        document_id=result.document_id,
        filename=result.filename,
        num_chunks=result.num_chunks,
        num_pages=result.num_pages,
    )


@app.get("/documents", response_model=list[DocumentInfo])
def list_documents():
    return document_registry.list_documents()


@app.delete("/documents/{document_id}", response_model=DeleteResponse)
def delete_document(document_id: str):
    existing = document_registry.get_document(document_id)
    if not existing:
        raise HTTPException(status_code=404, detail=f"Document {document_id} not found.")

    delete_document_vectors(document_id)
    document_registry.remove_document(document_id)

    return DeleteResponse(document_id=document_id, message="Document deleted.")


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    if request.document_id and not document_registry.get_document(request.document_id):
        raise HTTPException(status_code=404, detail=f"Document {request.document_id} not found.")

    result = answer_question(request.question, document_id=request.document_id, k=request.k)
    return QueryResponse(question=result.question, answer=result.answer, sources=result.sources)
