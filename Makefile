.PHONY: install sample data validate-data data-sample train prompt-ollama prompt-gemini prompt-gemini-zero compare test serve dashboard seed docker

install:
	pip install -e ".[dev]"

sample:
	python scripts/make_sample.py

data:            ## real data: pinned CFPB mirror (with narratives) + prepare
	python -m complaint_intel.data.download
	python -m complaint_intel.data.prepare

validate-data:   ## check the mirror against the official CFPB CSV (~6 GB download)
	python -m complaint_intel.data.download --source cfpb
	python -m complaint_intel.data.validate

data-sample:     ## synthetic sample, for a quick smoke run
	python -m complaint_intel.data.prepare --sample

train:
	python -m complaint_intel.train

prompt-ollama:   ## prompting comparison, local model (resumable)
	python -m complaint_intel.eval.run_prompting --backend ollama

prompt-gemini:   ## Gemini free tier, few-shot first (the stronger setup); resumable, needs GEMINI_API_KEY
	python -m complaint_intel.eval.run_prompting --backend gemini --mode few

prompt-gemini-zero:   ## Gemini zero-shot, after few-shot has finished (optional: may be dropped and noted)
	python -m complaint_intel.eval.run_prompting --backend gemini --mode zero

compare:   ## one results table + confusion matrices; picks the production router (ADR 007)
	python -m complaint_intel.eval.compare

test:
	pytest -q

serve:   ## routing API on :8000
	uvicorn complaint_intel.service.app:app --reload

dashboard:   ## complaints desk on :8501 (needs the API: make serve)
	streamlit run app/dashboard.py

seed:   ## about 300 test complaints through the API, some reviewed; safe to re-run
	python scripts/seed_demo.py

docker:
	docker compose up --build
