"""
Lightweight JSON-file registry of uploaded documents.

Chroma is great at similarity search but has no first-class concept of
"list all documents I've ingested" - it only knows about individual chunk
vectors and their metadata. This registry is a small side-table (keyed by
document_id) so the API/UI can list and delete whole documents without
scanning the vector store.

This is intentionally simple (a JSON file + a lock) - fine for a
single-process demo app. A production system would use a real database.
"""
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from app.config import get_settings
from app.models import DocumentInfo

_lock = threading.Lock()


def _registry_path() -> Path:
    settings = get_settings()
    return Path(settings.chroma_persist_dir) / "document_registry.json"


def _read_all() -> dict:
    path = _registry_path()
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_all(data: dict) -> None:
    path = _registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def register_document(document_id: str, filename: str, num_chunks: int, num_pages: int) -> DocumentInfo:
    with _lock:
        data = _read_all()
        record = {
            "document_id": document_id,
            "filename": filename,
            "num_chunks": num_chunks,
            "num_pages": num_pages,
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
        }
        data[document_id] = record
        _write_all(data)
        return DocumentInfo(**record)


def list_documents() -> List[DocumentInfo]:
    with _lock:
        data = _read_all()
        return [DocumentInfo(**record) for record in data.values()]


def get_document(document_id: str) -> Optional[DocumentInfo]:
    with _lock:
        data = _read_all()
        record = data.get(document_id)
        return DocumentInfo(**record) if record else None


def remove_document(document_id: str) -> bool:
    with _lock:
        data = _read_all()
        if document_id not in data:
            return False
        del data[document_id]
        _write_all(data)
        return True
