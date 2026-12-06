.PHONY: install data synth check eda baseline cv raw-features maskmlp gain-regression impute importance explain fairness calibrate school paper-replication model model-card app rank-demo test lint verify reproduce readme report release-check all clean

PY := .venv/bin/python

# Exactly the versions in uv.lock; --locked fails if pyproject and the lock disagree.
# Every extra: the reproduction gate needs boost (XGBoost, LightGBM) and
# explain (SHAP); the app needs app.
install:
	uv sync --locked --all-extras

# Pinned to a commit of the dataset repo; every file is checked against its sha256.
data:
	$(PY) tools/fetch_data.py

check:
	$(PY) -m ecri.cli check

synth:
	$(PY) -m ecri.cli synth

eda:
	$(PY) -m ecri.cli eda

baseline:
	$(PY) -m ecri.cli baseline --repeats 8

# Phase 2. Every comparison is repeated CV on shared folds (docs/findings.md F8).
cv:
	$(PY) -m ecri.cli cv --repeats 5

raw-features:
	$(PY) -m ecri.cli raw-features

# The next four use the gate's 4,000 resamples, so their reports show the same
# intervals as results/expected.json and the final report.
maskmlp:
	$(PY) -m ecri.cli maskmlp --repeats 10 --bootstrap 4000

gain-regression:
	$(PY) -m ecri.cli gain-regression --repeats 10 --bootstrap 4000

impute:
	$(PY) -m ecri.cli impute --repeats 5

importance:
	$(PY) -m ecri.cli importance --models logistic,random_forest --repeats 3

explain:
	$(PY) -m ecri.cli explain --repeats 3

fairness:
	$(PY) -m ecri.cli fairness --repeats 10 --bootstrap 4000

calibrate:
	$(PY) -m ecri.cli calibrate --repeats 5

school:
	$(PY) -m ecri.cli school --repeats 10

paper-replication:
	$(PY) -m ecri.cli paper-replication --all-targets --repeats 10 --bootstrap 4000

# T27/T28. `make model` writes models/logistic-RMwidRS_target/, which the app loads.
model:
	$(PY) -m ecri.cli model train --repeats 5
	$(PY) -m ecri.cli model verify

# T36: train a 10-repeat sidecar, then render the card from it and T34's CSV.
model-card: fairness
	$(PY) -m ecri.cli model train --repeats 10
	$(PY) -m ecri.cli model verify
	$(PY) -m ecri.cli model-card

# T37: `make install` includes the app extra; this serves the queue.
app:
	.venv/bin/streamlit run app/app.py

rank-demo: model
	$(PY) -m ecri.cli synth --features-only --rows 300
	$(PY) -m ecri.cli rank data/interim/synthetic_rank_input.csv --budget 20

test:
	$(PY) -m pytest --cov --cov-report=term-missing --cov-fail-under=90

lint:
	.venv/bin/ruff check src tests app tools
	.venv/bin/ruff format --check src tests app tools

verify:
	$(PY) tools/verify_target_rule.py

# T39: re-derive the headline numbers and compare them with results/expected.json.
reproduce:
	$(PY) -m ecri.cli reproduce

# Regenerate the README results table from results/expected.json.
readme:
	$(PY) -m ecri.cli readme

# T38: reproduce the committed measurements before rendering the final write-up.
report:
	$(PY) -m ecri.cli reproduce
	$(PY) -m ecri.cli report

# Everything that must pass before a release tag — see RELEASING.md.
release-check: lint test
	$(PY) tools/fetch_data.py --check
	$(PY) tools/verify_target_rule.py
	$(PY) -m ecri.cli readme --check
	$(PY) -m ecri.cli report --check
	$(PY) -m ecri.cli reproduce

# Every report in reports/, plus the saved model, regenerated from scratch.
all: check eda baseline cv raw-features maskmlp gain-regression impute importance explain calibrate school paper-replication model-card

clean:
	rm -rf reports/figures/*.png reports/*.md reports/*.csv data/interim/* data/processed/*
	rm -rf models/*/
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
