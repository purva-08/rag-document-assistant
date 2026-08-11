"""
Shared pytest fixtures.

Sets safe, isolated defaults (dummy API key, temp data dirs) BEFORE any
`app.*` module is imported, since app.config.get_settings() is cached and
reads from the environment on first call. Individual tests never make real
calls to Gemini - anything that would hit the network is monkeypatched at
the module boundary (see tests/test_api.py).
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TEST_DATA_DIR = Path(__file__).resolve().parent / ".tmp_data"
TEST_DATA_DIR.mkdir(exist_ok=True)

os.environ.setdefault("GEMINI_API_KEY", "test-key-not-real")
os.environ.setdefault("CHROMA_PERSIST_DIR", str(TEST_DATA_DIR / "chroma"))
os.environ.setdefault("UPLOAD_DIR", str(TEST_DATA_DIR / "uploads"))

import pytest  # noqa: E402

from app.config import get_settings  # noqa: E402


@pytest.fixture(autouse=True)
def _clear_settings_cache():
    """Ensure each test sees a fresh Settings() reflecting any monkeypatched env vars."""
    yield
    get_settings.cache_clear()
