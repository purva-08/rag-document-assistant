"""
LLM-as-judge evaluation script.

Runs every question in eval_dataset.json through the actual RAG pipeline
(app.rag_chain.answer_question - the same code path the API uses), then
asks a second Gemini model to grade each answer against a reference answer
on three axes:

    faithfulness  - is the answer grounded in the retrieved context, with no
                    fabricated claims? (this is the classic RAG hallucination
                    check)
    relevance     - does the answer actually address the question asked?
    completeness  - does it cover the key facts present in the reference
                    answer?

Each axis is scored 1-5 by the judge model. Results are written to
eval/results/eval_report.json (raw) and eval/results/eval_report.md
(human-readable table), and a summary is printed to the console.

Usage:
    python eval/llm_judge.py
    python eval/llm_judge.py --dataset eval/eval_dataset.json --limit 3

Requires GEMINI_API_KEY to be set (see .env.example) and at least one
document already ingested - if the vector store is empty, this script
will generate and ingest the bundled sample PDF automatically.
"""
import argparse
import json
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.prompts import ChatPromptTemplate  # noqa: E402
from langchain_google_genai import ChatGoogleGenerativeAI  # noqa: E402

from app import document_registry  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.ingestion import ingest_pdf  # noqa: E402
from app.rag_chain import answer_question  # noqa: E402

JUDGE_SYSTEM_PROMPT = """You are an impartial evaluator for a Retrieval-Augmented Generation (RAG) \
system. You will be shown a question, the retrieved context the system had access to, a reference \
(ground-truth) answer, and the system's actual answer.

Score the system's answer from 1 (very poor) to 5 (excellent) on each of these axes:

- faithfulness: Is every claim in the answer supported by the retrieved context? Penalize any \
fabricated or unsupported claims heavily, even if they happen to be true. If the reference answer \
says the document does not contain the information and the system correctly says so, that is a 5.
- relevance: Does the answer directly and clearly address the question asked?
- completeness: Does the answer cover the key facts present in the reference answer?

Respond with ONLY a JSON object, no markdown fences, no commentary, in exactly this shape:
{{"faithfulness": <1-5 int>, "relevance": <1-5 int>, "completeness": <1-5 int>, "reasoning": "<one or two sentence justification>"}}
"""

JUDGE_HUMAN_PROMPT = """Question:
{question}

Retrieved context given to the system:
{context}

Reference answer:
{reference_answer}

System's answer:
{answer}
"""


def _ensure_documents_ingested() -> None:
    if document_registry.list_documents():
        return

    print("No documents found in the vector store - generating and ingesting the sample PDF...")
    from scripts.generate_sample_pdf import build_pdf

    sample_path = build_pdf()
    result = ingest_pdf(str(sample_path), sample_path.name)
    document_registry.register_document(
        document_id=result.document_id,
        filename=result.filename,
        num_chunks=result.num_chunks,
        num_pages=result.num_pages,
    )
    print(f"Ingested {sample_path.name}: {result.num_chunks} chunks from {result.num_pages} pages.\n")


def _parse_judge_response(raw_text: str) -> dict:
    text = raw_text.strip()
    text = re.sub(r"^```(json)?|```$", "", text, flags=re.MULTILINE).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            return json.loads(match.group())
        raise


def judge_answer(judge_llm: ChatGoogleGenerativeAI, question: str, context: str,
                  reference_answer: str, answer: str) -> dict:
    prompt = ChatPromptTemplate.from_messages(
        [("system", JUDGE_SYSTEM_PROMPT), ("human", JUDGE_HUMAN_PROMPT)]
    )
    chain = prompt | judge_llm
    response = chain.invoke(
        {"question": question, "context": context, "reference_answer": reference_answer, "answer": answer}
    )
    return _parse_judge_response(response.content)


def run_eval(dataset_path: Path, limit: int = None) -> dict:
    settings = get_settings()
    _ensure_documents_ingested()

    dataset = json.loads(dataset_path.read_text())
    if limit:
        dataset = dataset[:limit]

    judge_llm = ChatGoogleGenerativeAI(
        model=settings.judge_model,
        google_api_key=settings.gemini_api_key,
        temperature=0.0,
    )

    results = []
    for i, item in enumerate(dataset, start=1):
        question = item["question"]
        reference_answer = item["reference_answer"]
        print(f"[{i}/{len(dataset)}] {question}")

        rag_result = answer_question(question)
        context = "\n\n".join(f"[{s.citation_id}] {s.snippet}" for s in rag_result.sources) or "(no context retrieved)"

        try:
            scores = judge_answer(judge_llm, question, context, reference_answer, rag_result.answer)
        except Exception as exc:  # noqa: BLE001
            scores = {"faithfulness": None, "relevance": None, "completeness": None,
                      "reasoning": f"Judge parsing failed: {exc}"}

        results.append(
            {
                "question": question,
                "reference_answer": reference_answer,
                "system_answer": rag_result.answer,
                "num_sources": len(rag_result.sources),
                "scores": scores,
            }
        )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": settings.gemini_model,
        "judge_model": settings.judge_model,
        "num_questions": len(results),
        "results": results,
        "averages": _compute_averages(results),
    }


def _compute_averages(results: list) -> dict:
    axes = ["faithfulness", "relevance", "completeness"]
    averages = {}
    for axis in axes:
        values = [r["scores"].get(axis) for r in results if isinstance(r["scores"].get(axis), (int, float))]
        averages[axis] = round(statistics.mean(values), 2) if values else None
    scored = [v for v in averages.values() if v is not None]
    averages["overall"] = round(statistics.mean(scored), 2) if scored else None
    return averages


def write_reports(report: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "eval_report.json"
    json_path.write_text(json.dumps(report, indent=2))

    md_lines = [
        "# RAG Evaluation Report",
        "",
        f"- Generated: {report['generated_at']}",
        f"- Answering model: `{report['model']}`",
        f"- Judge model: `{report['judge_model']}`",
        f"- Questions evaluated: {report['num_questions']}",
        "",
        "## Average scores (1-5)",
        "",
        "| Faithfulness | Relevance | Completeness | Overall |",
        "|---|---|---|---|",
        f"| {report['averages']['faithfulness']} | {report['averages']['relevance']} "
        f"| {report['averages']['completeness']} | **{report['averages']['overall']}** |",
        "",
        "## Per-question results",
        "",
        "| # | Question | Faithfulness | Relevance | Completeness | Reasoning |",
        "|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(report["results"], start=1):
        s = r["scores"]
        reasoning = (s.get("reasoning") or "").replace("|", "/").replace("\n", " ")
        md_lines.append(
            f"| {i} | {r['question']} | {s.get('faithfulness')} | {s.get('relevance')} "
            f"| {s.get('completeness')} | {reasoning} |"
        )

    md_path = output_dir / "eval_report.md"
    md_path.write_text("\n".join(md_lines))

    print(f"\nWrote {json_path}")
    print(f"Wrote {md_path}")


def main():
    parser = argparse.ArgumentParser(description="Run LLM-as-judge evaluation of the RAG pipeline.")
    parser.add_argument("--dataset", type=Path, default=Path(__file__).parent / "eval_dataset.json")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--limit", type=int, default=None, help="Only evaluate the first N questions.")
    args = parser.parse_args()

    report = run_eval(args.dataset, limit=args.limit)
    write_reports(report, args.output_dir)

    avg = report["averages"]
    print("\n=== Summary ===")
    print(f"Faithfulness:  {avg['faithfulness']} / 5")
    print(f"Relevance:     {avg['relevance']} / 5")
    print(f"Completeness:  {avg['completeness']} / 5")
    print(f"Overall:       {avg['overall']} / 5")


if __name__ == "__main__":
    main()
