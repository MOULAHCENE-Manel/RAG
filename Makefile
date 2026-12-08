.PHONY: install test lint eval demo serve

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check src tests

eval:
	rag eval --data data/sample --dataset eval/golden.jsonl --thresholds eval/thresholds.json --out reports

demo:
	rag sync data/sample
	rag query "Combien de jours de télétravail par semaine ?" --user alice --groups commercial
	rag query "Quel est le salaire d'un ingénieur confirmé ?" --user alice --groups commercial
	rag query "Quel est le salaire d'un ingénieur confirmé ?" --user carla --groups rh

serve:
	rag serve --host 0.0.0.0 --port 8000
