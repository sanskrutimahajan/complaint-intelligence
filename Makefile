.PHONY: install sample data validate-data data-sample train test serve docker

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

test:
	pytest -q

serve:
	uvicorn complaint_intel.service.app:app --reload

docker:
	docker compose up --build
