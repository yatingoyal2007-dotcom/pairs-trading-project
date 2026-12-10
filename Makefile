.PHONY: install test pipeline experiments dashboard forward-picks forward-results

install:
	pip install -r requirements.txt

test:
	python3 -m pytest -q

pipeline:
	python3 scripts/run_pipeline.py

experiments:
	python3 scripts/run_pipeline.py --experiments

dashboard:
	python3 -m pairs_breakdown.dashboard

forward-picks:
	python3 -m pairs_breakdown.forward picks

forward-results:
	python3 -m pairs_breakdown.forward results
