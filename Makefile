.PHONY: install run-api run-frontend eval sample-pdf test

install:
	pip install -r requirements-dev.txt

sample-pdf:
	python scripts/generate_sample_pdf.py

run-api:
	uvicorn app.main:app --reload --port 8000

run-frontend:
	streamlit run frontend/streamlit_app.py

eval:
	python eval/llm_judge.py

test:
	pytest -v
