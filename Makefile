PYTHON ?= python

.PHONY: install test data tune evaluate figures tables extras

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e . --no-deps

test:
	$(PYTHON) -m pytest -q

data:
	$(PYTHON) scripts/download_data.py

tune:
	$(PYTHON) scripts/run_tuning.py

evaluate:
	$(PYTHON) scripts/run_test.py
	$(PYTHON) scripts/run_statistics.py
	$(PYTHON) scripts/run_added_checks.py

figures:
	$(PYTHON) scripts/make_figures.py

tables:
	$(PYTHON) scripts/make_tables.py

extras:
	$(PYTHON) scripts/run_posthoc_scaling.py
	$(PYTHON) scripts/run_efficiency.py
