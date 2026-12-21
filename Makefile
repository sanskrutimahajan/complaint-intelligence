.PHONY: install sample data validate-data data-sample train calibrate calibrate-encoder calibrate-lora prompt-ollama prompt-gemini prompt-gemini-zero gemini-usage compare test serve dashboard dashboard-install dashboard-test dashboard-e2e seed demo-reset spacy-models redaction-report rotate-key retention docker

SPACY_MODELS_URL = https://github.com/explosion/spacy-models/releases/download
SPACY_VERSION = 3.8.0

install:
	pip install -e ".[dev]"
	$(MAKE) spacy-models

spacy-models:   ## spaCy English models for redaction: small (tests, CI) and large (the service). Never fetched at run time.
	pip install "$(SPACY_MODELS_URL)/en_core_web_sm-$(SPACY_VERSION)/en_core_web_sm-$(SPACY_VERSION)-py3-none-any.whl" \
	            "$(SPACY_MODELS_URL)/en_core_web_lg-$(SPACY_VERSION)/en_core_web_lg-$(SPACY_VERSION)-py3-none-any.whl"

rotate-key:   ## re-encrypt stored text with the newest key in TEXT_ENCRYPTION_KEYS (also encrypts any clear text)
	python scripts/rotate_text_key.py

retention:   ## delete complaint text older than RETENTION_DAYS (default 365); decisions and reviews stay. DRY=1 to preview. Not scheduled.
	python -m complaint_intel.retention $(if $(DRY),--dry-run,)

redaction-report:   ## recall per type and precision on the synthetic PII complaints, both spaCy models; fails below 100% card/SSN recall
	python -m complaint_intel.privacy.evaluate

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

calibrate:   ## calibrate TF-IDF confidence and re-tune the thresholds on validation: model v0.2 (ADR 009). After make train
	python -m complaint_intel.calibrate

calibrate-encoder:   ## same for the encoder, from Colab's saved probabilities
	python -m complaint_intel.calibrate --kind encoder

calibrate-lora:
	python -m complaint_intel.calibrate --kind lora

prompt-ollama:   ## prompting comparison, local model (resumable)
	python -m complaint_intel.eval.run_prompting --backend ollama

prompt-gemini:   ## Gemini free tier, few-shot first (the stronger setup); resumable, needs GEMINI_API_KEY
	python -m complaint_intel.eval.run_prompting --backend gemini --mode few

prompt-gemini-zero:   ## Gemini zero-shot: scores the 200 answers already saved, sends no requests (subset row)
	python -m complaint_intel.eval.run_prompting --backend gemini --mode zero --score-cached

gemini-usage:   ## requests sent vs answers saved, per quota day, from artifacts/logs/gemini_runs.jsonl
	python -m complaint_intel.eval.run_prompting --backend gemini --usage

compare:   ## one results table + confusion matrices; picks the production router (ADR 007)
	python -m complaint_intel.eval.compare

test:
	pytest -q

serve:   ## routing API on :8000
	uvicorn complaint_intel.service.app:app --reload

dashboard:   ## complaints desk (Next.js) on :3000; needs the API (make serve). First run: make dashboard-install
	cd dashboard && npm run dev

dashboard-install:
	cd dashboard && npm ci

dashboard-test:   ## lint, unit tests, build
	cd dashboard && npm run lint && npm test && npm run build

dashboard-e2e:   ## one Playwright smoke test against a running API + dashboard (make serve, make seed, make dashboard)
	cd dashboard && npm run e2e

seed:   ## about 300 test complaints through the API, some reviewed; safe to re-run (needs INTAKE_API_KEY, DEMO_* passwords)
	python scripts/seed_demo.py

demo-reset:   ## DEMO_MODE only: delete all demo complaints, reviews, sessions and access log (accounts kept), then re-seed. Not scheduled.
	python scripts/demo_reset.py && python scripts/seed_demo.py

docker:
	docker compose up --build
