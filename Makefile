.PHONY: install test unit validation evals datasets validation-report benchmark demo serve docker

install:
	pip install -e ".[dev,jax]"

unit:
	pytest tests/unit -q

validation:
	pytest tests/validation -q

test: unit validation

evals:
	python -m ccr.agent.evals.run_evals --paths 2000

datasets:
	python scripts/run_datasets.py --paths 10000

validation-report:
	python scripts/validation_report.py

benchmark:
	python scripts/benchmark.py

demo:
	python scripts/demo.py

serve:
	uvicorn ccr.service.api:app --port 8000

docker:
	docker compose -f docker/docker-compose.yml up --build
