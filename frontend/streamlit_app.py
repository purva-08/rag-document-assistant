"""
Streamlit demo UI for the RAG Document Assistant.

Talks to the FastAPI backend over HTTP (see app/main.py) - it holds no
LangChain/Gemini logic of its own, which keeps the "brain" of the app
testable independently of the UI.

Run with:  streamlit run frontend/streamlit_app.py
(with the API already running, e.g. `make run-api`)
"""
import os

import requests
import streamlit as st

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")

st.set_page_config(page_title="RAG Document Assistant", page_icon="📄", layout="wide")


def api_get(path: str, **kwargs):
    return requests.get(f"{API_BASE_URL}{path}", timeout=30, **kwargs)


def api_post(path: str, **kwargs):
    return requests.post(f"{API_BASE_URL}{path}", timeout=120, **kwargs)


def api_delete(path: str, **kwargs):
    return requests.delete(f"{API_BASE_URL}{path}", timeout=30, **kwargs)


@st.cache_data(ttl=5)
def fetch_documents():
    resp = api_get("/documents")
    resp.raise_for_status()
    return resp.json()


# ---------------------------------------------------------------------------
# Sidebar: upload + document management
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("📄 RAG Document Assistant")
    st.caption("LangChain + Gemini + ChromaDB")

    try:
        health = api_get("/health").json()
        key_ok = health.get("gemini_api_key_configured", False)
        st.success(f"API connected · model: {health.get('gemini_model')}")
        if not key_ok:
            st.warning("GEMINI_API_KEY is not set on the backend. Requests to Gemini will fail.")
    except requests.exceptions.RequestException:
        st.error(f"Can't reach the API at {API_BASE_URL}. Is it running? (`make run-api`)")
        st.stop()

    st.divider()
    st.subheader("Upload a PDF")
    uploaded_file = st.file_uploader("Choose a PDF", type=["pdf"])
    if uploaded_file is not None and st.button("Ingest document", type="primary", use_container_width=True):
        with st.spinner("Chunking and embedding..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
            resp = api_post("/documents/upload", files=files)
        if resp.ok:
            data = resp.json()
            st.success(f"Ingested '{data['filename']}' — {data['num_chunks']} chunks from {data['num_pages']} pages.")
            fetch_documents.clear()
        else:
            st.error(f"Upload failed: {resp.text}")

    st.divider()
    st.subheader("Documents")
    try:
        docs = fetch_documents()
    except requests.exceptions.RequestException:
        docs = []

    if not docs:
        st.caption("No documents ingested yet.")
    else:
        for doc in docs:
            with st.container(border=True):
                st.markdown(f"**{doc['filename']}**")
                st.caption(f"{doc['num_chunks']} chunks · {doc['num_pages']} pages")
                if st.button("Delete", key=f"del-{doc['document_id']}"):
                    api_delete(f"/documents/{doc['document_id']}")
                    fetch_documents.clear()
                    st.rerun()

# ---------------------------------------------------------------------------
# Main panel: ask questions
# ---------------------------------------------------------------------------
st.header("Ask a question")

try:
    docs = fetch_documents()
except requests.exceptions.RequestException:
    docs = []

doc_options = {"All documents": None}
doc_options.update({f"{d['filename']}": d["document_id"] for d in docs})

col1, col2 = st.columns([3, 1])
with col1:
    question = st.text_input(
        "Question",
        placeholder="e.g. How many vacation days do employees get per year?",
        label_visibility="collapsed",
    )
with col2:
    scope_label = st.selectbox("Scope", list(doc_options.keys()), label_visibility="collapsed")

ask_disabled = not docs
if ask_disabled:
    st.info("Upload a PDF in the sidebar to get started.")

if st.button("Ask", type="primary", disabled=ask_disabled) and question.strip():
    with st.spinner("Retrieving context and asking Gemini..."):
        payload = {"question": question, "document_id": doc_options[scope_label]}
        resp = api_post("/query", json=payload)

    if not resp.ok:
        st.error(f"Query failed: {resp.text}")
    else:
        data = resp.json()
        st.markdown("### Answer")
        st.write(data["answer"])

        if data["sources"]:
            st.markdown("### Sources")
            for src in data["sources"]:
                with st.expander(f"[{src['citation_id']}] {src['filename']} — page {src['page']}"):
                    st.write(src["snippet"])
        else:
            st.caption("No sources were retrieved for this answer.")
