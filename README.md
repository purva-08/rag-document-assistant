<div align="center">

# RAG Document Assistant

Upload a PDF, ask questions about it in plain English, and get answers grounded in the document — with citations back to the exact page they came from.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-RAG%20pipeline-1C3C3C?logo=langchain&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini%20API-LLM%20%2B%20Embeddings-8E75B2?logo=googlegemini&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-FF6F00)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?logo=streamlit&logoColor=white)

</div>

## What it does

1. You upload a PDF through a Streamlit UI (or `curl`).
2. The backend loads it, splits it into overlapping chunks, embeds each chunk with a Gemini embedding model, and stores the vectors in a local ChromaDB collection alongside metadata (which document, which page).
3. You ask a question. The question is embedded the same way, ChromaDB returns the most similar chunks, and those chunks are handed to Gemini as context with instructions to answer *only* from that context and cite which chunk(s) it used.
4. You get back an answer with numbered citations `[1]`, `[2]`, ... each mapping to a source document, page number, and text snippet you can expand and verify.

## Why RAG matters

A general-purpose LLM only knows what was in its training data — it has no idea what's in *your* PDF, and if you ask it anyway, it will often confidently make something up. Retrieval-Augmented Generation fixes this by inserting a retrieval step before generation: instead of asking the model to answer from memory, you search your own documents for the most relevant passages and give the model *those specific passages* as context, then ask it to answer using only what's in front of it.

This gets you three things a plain chatbot can't offer: answers grounded in a specific, verifiable source; citations so a human can check the model's work instead of trusting it blindly; and the ability to answer questions about documents the model has never seen and that may be private, current, or both. It's the standard architecture behind most "chat with your documents/knowledge base" products, and it's also why this repo includes an LLM-as-judge eval — grounding is a property you have to actually measure, not something you get for free just by calling it "RAG."

## Architecture

![Architecture diagram](docs/architecture-diagram.png)

| Layer | Choice | Why |
|---|---|---|
| Orchestration | **LangChain** | `pypdf`-backed page loading, `RecursiveCharacterTextSplitter`, and the Chroma/Gemini integrations give a consistent `Document` abstraction across ingestion and retrieval. |
| LLM + embeddings | **Gemini API** (`gemini-2.5-flash` + `text-embedding-004`, both configurable) | Fast, cheap, generous free tier — good for a demo that's actually runnable on someone else's machine. |
| Vector store | **ChromaDB**, persisted to disk | Zero external infrastructure — no server to stand up, unlike Elasticsearch. Good fit for a single-user demo; the vector store access is isolated in `app/vector_store.py` so swapping in Elasticsearch later is a contained change. |
| API | **FastAPI** | `/documents/upload`, `/documents`, `/query`, `/health` — typed request/response models, auto-generated docs at `/docs`. |
| Frontend | **Streamlit** | Upload, document management, and a question box with expandable source citations — a few hundred lines, no separate JS build step. |
| Eval | **LLM-as-judge** (`eval/llm_judge.py`) | A second Gemini call scores every answer on faithfulness, relevance, and completeness against a reference answer. |

## Project structure

```
rag-document-assistant/
├── app/
│   ├── main.py              # FastAPI routes
│   ├── rag_chain.py         # retrieve → prompt → Gemini → cited answer
│   ├── ingestion.py         # PDF load → chunk → embed → store
│   ├── vector_store.py      # Chroma + Gemini embeddings wrapper
│   ├── document_registry.py # tracks uploaded documents for list/delete
│   ├── models.py            # Pydantic request/response schemas
│   └── config.py            # settings from environment variables
├── frontend/streamlit_app.py
├── eval/
│   ├── eval_dataset.json    # 10 Q&A pairs (incl. one "not in the doc" trap question)
│   └── llm_judge.py         # scores the RAG pipeline's answers
├── scripts/generate_sample_pdf.py  # builds a fact-dense sample PDF for demos/eval
├── tests/                   # pytest suite, Gemini calls mocked out
├── docs/architecture-diagram.svg
├── requirements.txt
└── docker-compose.yml
```

## Running it with your own Gemini API key

### 1. Get a key

Grab a free API key from [Google AI Studio](https://aistudio.google.com/apikey).

### 2. Configure

```bash
git clone <your-repo-url>
cd rag-document-assistant
cp .env.example .env
# then edit .env and set GEMINI_API_KEY=<your key>
```

### 3a. Run locally with Python

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

# Terminal 1 — API
uvicorn app.main:app --reload --port 8000

# Terminal 2 — UI
streamlit run frontend/streamlit_app.py
```

Open http://localhost:8501, upload a PDF, and start asking questions. API docs are at http://localhost:8000/docs.

### 3b. Run with Docker Compose

```bash
docker compose up --build
```

This starts the API on `:8000` and Streamlit on `:8501`, both reading `GEMINI_API_KEY` from `.env`.

### Don't have a PDF handy?

```bash
python scripts/generate_sample_pdf.py
```

This generates `data/sample/sample.pdf` — a short fictional employee handbook with clear, checkable facts (vacation days, remote work policy, parental leave, etc.) that pairs with the questions below and with `eval/eval_dataset.json`.

## Example questions and answers

Asked against the generated sample handbook (`python scripts/generate_sample_pdf.py`, then uploaded):

> **Q: How many vacation days do employees get per year?**
> A: Full-time employees accrue 20 vacation days per calendar year [1]. Up to 5 unused days may roll over into the next year [1].
> *Sources: [1] sample.pdf, page 1*

> **Q: How many days per week can employees work remotely?**
> A: Employees may work remotely up to 3 days per week, and remote days must be coordinated with their manager at least 24 hours in advance [1].
> *Sources: [1] sample.pdf, page 1*

> **Q: Does the handbook say anything about stock options?**
> A: No — the provided context does not mention stock options or equity compensation, so I can't answer this from the document.
> *Sources: none retrieved*

That third example is intentional: a RAG system that's actually grounded should say "not in this document" rather than inventing a plausible-sounding answer. The eval script checks exactly this.

## Evaluating answer quality (LLM-as-judge)

```bash
python eval/llm_judge.py
```

If no documents have been ingested yet, the script automatically generates and ingests the sample handbook so it works out of the box. For each of the 10 questions in `eval/eval_dataset.json`, it runs the real RAG pipeline, then asks a second Gemini model (`GEMINI_JUDGE_MODEL`, default `gemini-2.5-pro`) to score the answer 1-5 on:

- **Faithfulness** — is every claim actually supported by the retrieved context, with no fabrication?
- **Relevance** — does it address the question asked?
- **Completeness** — does it cover what the reference answer covers?

Results are written to `eval/results/eval_report.json` and `eval/results/eval_report.md` (per-question scores + reasoning), and a summary prints to the console:

```
=== Summary ===
Faithfulness:  4.8 / 5
Relevance:     5.0 / 5
Completeness:  4.6 / 5
Overall:       4.8 / 5
```

(Your actual numbers will vary run to run — LLM judges aren't perfectly deterministic even at `temperature=0`.)

## Tests

```bash
pytest -v
```

Covers chunking/metadata tagging, the document registry, and all API endpoints. No test makes a real call to Gemini — the LLM and embedding calls are mocked at the module boundary, so the suite runs without an API key or network access.

## Design notes / limitations

- **Single-process demo, not production-grade.** The document registry is a JSON file with a thread lock — fine for one FastAPI worker, not for a multi-worker or multi-instance deployment. A real deployment would swap this for a database.
- **ChromaDB over Elasticsearch.** Chosen so the whole thing runs with zero external infrastructure. `app/vector_store.py` isolates all vector-store-specific code, so swapping in Elasticsearch (e.g., via `langchain-elasticsearch`) is a contained change, not a rewrite.
- **Citations are chunk-level, not sentence-level.** The model is asked to cite which retrieved chunk(s) support each claim, not to pinpoint an exact sentence within a chunk.
