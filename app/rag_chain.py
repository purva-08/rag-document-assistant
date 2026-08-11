"""
The actual "RAG" part: retrieve relevant chunks from Chroma, stuff them into
a prompt as numbered sources, and ask Gemini to answer using only that
context - citing which source(s) it used.

Kept deliberately explicit (retrieve -> format -> prompt -> invoke) rather
than hidden behind a black-box LangChain "chain" abstraction, so it's easy
to see exactly what's sent to the LLM and to recover the source documents
for citations, which a naive RetrievalQA chain makes awkward.
"""
from dataclasses import dataclass
from functools import lru_cache
from typing import List, Optional

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import get_settings
from app.models import SourceCitation
from app.vector_store import similarity_search

SYSTEM_PROMPT = """You are a careful research assistant that answers questions using ONLY the \
numbered context excerpts provided below. Each excerpt is taken from an uploaded PDF.

Rules:
1. Base your answer strictly on the provided context. Do not use outside knowledge.
2. Cite the excerpt(s) you used with bracketed numbers like [1] or [2][3], placed right after \
the claim they support.
3. If the context does not contain enough information to answer, say so plainly instead of \
guessing - do not fabricate an answer.
4. Be concise and direct. Prefer a few well-cited sentences over a long essay.

Context:
{context}
"""

HUMAN_PROMPT = "Question: {question}"


@dataclass
class RagAnswer:
    question: str
    answer: str
    sources: List[SourceCitation]


@lru_cache
def get_llm() -> ChatGoogleGenerativeAI:
    settings = get_settings()
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.gemini_api_key,
        temperature=0.2,
    )


def _format_context(docs: List[Document]) -> str:
    blocks = []
    for i, doc in enumerate(docs, start=1):
        filename = doc.metadata.get("filename", "unknown")
        page = doc.metadata.get("page", "?")
        blocks.append(f"[{i}] (source: {filename}, page {page})\n{doc.page_content.strip()}")
    return "\n\n".join(blocks)


def _to_citations(docs: List[Document]) -> List[SourceCitation]:
    citations = []
    for i, doc in enumerate(docs, start=1):
        content = doc.page_content.strip().replace("\n", " ")
        snippet = content[:280] + ("..." if len(content) > 280 else "")
        citations.append(
            SourceCitation(
                citation_id=i,
                document_id=doc.metadata.get("document_id", "unknown"),
                filename=doc.metadata.get("filename", "unknown"),
                page=doc.metadata.get("page", 0),
                snippet=snippet,
            )
        )
    return citations


def answer_question(question: str, document_id: Optional[str] = None, k: Optional[int] = None) -> RagAnswer:
    settings = get_settings()
    top_k = k or settings.retrieval_k

    docs = similarity_search(question, k=top_k, document_id=document_id)

    if not docs:
        return RagAnswer(
            question=question,
            answer=(
                "I couldn't find any relevant content to answer this question. "
                "Make sure you've uploaded a document, or try rephrasing your question."
            ),
            sources=[],
        )

    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("human", HUMAN_PROMPT)]
    )
    chain = prompt | get_llm()

    response = chain.invoke({"context": _format_context(docs), "question": question})
    answer_text = response.content if hasattr(response, "content") else str(response)

    return RagAnswer(question=question, answer=answer_text, sources=_to_citations(docs))
