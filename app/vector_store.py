"""
Thin wrapper around a Chroma vector store using Gemini embeddings.

Kept as a small module (rather than scattering Chroma calls across the
codebase) so the embedding model or vector store backend can be swapped
later (e.g. for Elasticsearch) without touching ingestion.py or rag_chain.py.
"""
from functools import lru_cache
from typing import List, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app.config import get_settings


@lru_cache
def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    settings = get_settings()
    return GoogleGenerativeAIEmbeddings(
        model=settings.gemini_embedding_model,
        google_api_key=settings.gemini_api_key,
    )


@lru_cache
def get_vector_store() -> Chroma:
    settings = get_settings()
    return Chroma(
        collection_name=settings.chroma_collection_name,
        embedding_function=get_embeddings(),
        persist_directory=settings.chroma_persist_dir,
    )


def add_documents(chunks: List[Document]) -> List[str]:
    """Embed and persist a list of chunked LangChain Documents."""
    store = get_vector_store()
    return store.add_documents(chunks)


def similarity_search(query: str, k: int, document_id: Optional[str] = None) -> List[Document]:
    """Retrieve the top-k most relevant chunks, optionally scoped to one document."""
    store = get_vector_store()
    search_filter = {"document_id": document_id} if document_id else None
    return store.similarity_search(query, k=k, filter=search_filter)


def delete_document(document_id: str) -> None:
    """Remove every chunk belonging to a document from the vector store."""
    store = get_vector_store()
    store._collection.delete(where={"document_id": document_id})
