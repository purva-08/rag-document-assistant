"""
Generates a small, fact-dense sample PDF (data/sample/sample.pdf) so the
app and the eval script are usable immediately, without requiring you to
find your own PDF first.

The content is a fictional employee handbook with clear, unambiguous facts
(numbers, dates, policies) - good for both manually testing citations and
for the LLM-as-judge eval dataset in eval/eval_dataset.json, which asks
questions with known correct answers drawn from this exact document.

Run with: python scripts/generate_sample_pdf.py
"""
from pathlib import Path

from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, ListFlowable, ListItem

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "sample" / "sample.pdf"


def build_pdf(output_path: Path = OUTPUT_PATH) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    title_style = styles["Title"]
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], spaceBefore=14, spaceAfter=6)
    body = styles["BodyText"]

    doc = SimpleDocTemplate(str(output_path), pagesize=LETTER,
                             topMargin=0.9 * inch, bottomMargin=0.9 * inch)

    story = [
        Paragraph("Northwind Traveling Gear Co.", title_style),
        Paragraph("Employee Handbook — Remote Work, Time Off & Benefits", styles["Heading3"]),
        Spacer(1, 0.25 * inch),

        Paragraph("1. Company Overview", h2),
        Paragraph(
            "Northwind Traveling Gear Co. was founded in 2011 and designs outdoor and travel "
            "equipment. The company is headquartered in Portland, Oregon, and employs staff "
            "across North America and Europe, with most teams operating in a hybrid or fully "
            "remote capacity.",
            body,
        ),

        Paragraph("2. Remote Work Policy", h2),
        Paragraph(
            "Employees may work remotely up to 3 days per week. Remote work days must be "
            "coordinated with your manager at least 24 hours in advance. Employees working "
            "remotely must be reachable during core hours (10am-3pm in their team's primary "
            "time zone) and must be located within 3 hours of their team's primary time zone "
            "unless an exception is approved by HR.",
            body,
        ),

        Paragraph("3. Paid Time Off", h2),
        Paragraph(
            "Full-time employees accrue 20 vacation days and 10 sick days per calendar year. "
            "Up to 5 unused vacation days may be rolled over into the following year; any "
            "remaining balance beyond that is forfeited on December 31st. Sick days do not "
            "roll over.",
            body,
        ),

        Paragraph("4. Parental Leave", h2),
        Paragraph(
            "Northwind offers 16 weeks of fully paid parental leave for all new parents "
            "(birth, adoption, or foster placement), regardless of gender, to be taken within "
            "12 months of the qualifying event.",
            body,
        ),

        Paragraph("5. Resignation Notice", h2),
        Paragraph(
            "Employees who wish to resign are asked to provide at least 30 days of written "
            "notice to their manager and to HR so that a knowledge-transfer plan can be put "
            "in place.",
            body,
        ),

        Paragraph("6. Health Benefits", h2),
        Paragraph(
            "The company covers 90% of medical, dental, and vision insurance premiums for "
            "employees, and 70% for dependents. Coverage becomes effective on the first day "
            "of the month following 30 days of employment.",
            body,
        ),

        Paragraph("7. Home Office Stipend", h2),
        Paragraph(
            "Employees who work remotely at least one day per week receive an annual home "
            "office equipment stipend of $1,000, which can be used for a desk, chair, monitor, "
            "or other approved equipment.",
            body,
        ),

        Paragraph("8. Expense Reimbursement", h2),
        Paragraph(
            "Business expenses must be submitted for reimbursement within 60 days of the "
            "expense date. Any single expense over $500 requires prior written approval from "
            "the employee's manager.",
            body,
        ),
    ]

    doc.build(story)
    return output_path


if __name__ == "__main__":
    path = build_pdf()
    print(f"Sample PDF written to {path}")
