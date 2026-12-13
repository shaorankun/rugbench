# Regenerate every Week 5 table, SHAP summary, figure, and manifest from raw/Step 5 outputs:
#   make results   (or on Windows without make: python scripts/reproduce_results.py)
PY ?= python

results: raw tables shap figures manifest

raw:
	$(PY) scripts/export_week5_raw.py
	$(PY) scripts/export_onchain_raw.py

test-contracts:
	$(PY) -m pytest contracts/tests/ --junitxml=results/raw/T3_T4_tests.xml

tables: raw
	$(PY) scripts/build_week5_tables.py

shap:
	$(PY) scripts/run_shap_and_errors.py

figures: raw shap
	$(PY) scripts/make_paper_figures.py

manifest: tables shap figures
	$(PY) scripts/generate_manifest.py

audit:
	$(PY) scripts/run_phase2_audits.py

.PHONY: results raw tables shap figures manifest test-contracts audit

