PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest
RUFF ?= .venv/bin/ruff
UV ?= uv

.PHONY: setup test lint demo paper ui clean

setup:
	@if [ ! -x $(PYTHON) ]; then \
		$(UV) venv --python 3.11 .venv && \
		$(UV) pip install --python $(PYTHON) -r requirements.txt setuptools; \
	fi
	$(UV) pip install --python $(PYTHON) --no-build-isolation -e . --no-deps

test:
	$(PYTEST) -v

lint:
	$(RUFF) check .

demo:
	$(PYTHON) -m phantomforge.cli demo

paper:
	$(PYTHON) experiments/run_all.py

ui:
	$(PYTHON) -m streamlit run app.py

clean:
	rm -rf outputs/ .pytest_cache/ src/*.egg-info
