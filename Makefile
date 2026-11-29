# ct-release-gate. Research use only.
# `make install` sets up .venv with ctgate installed in editable mode, then `check-install`.
# Don't keep the repo in an iCloud-synced folder: iCloud marks everything under .venv as
# hidden, and Python 3.11 skips hidden .pth files, so the editable install is invisible
# ("No module named 'ctgate'"); check-install detects it. Scripts in scripts/ put src/ on
# their own path, and the ctgate command below is run with PYTHONPATH=src as a fallback.
# After moving the clone, `rm -rf .venv && make install` (the venv holds absolute paths).
PY      ?= .venv/bin/python
CTGATE  ?= PYTHONPATH=src .venv/bin/ctgate
RUN     ?= demo-$(shell date -u +%Y%m%dT%H%M%S)
ACTOR   ?= $(USER)
DEMO_N  ?= 5
# The demo writes to its own ledger so demo runs never mix with the real audit trail.
DEMO_LEDGER ?= ledger/demo.jsonl

.PHONY: install check-install demo test lint

install:
	[ -x $(PY) ] || uv venv --python 3.11 .venv
	uv pip install --python $(PY) -e ".[dev,totalseg]"
	$(MAKE) check-install

check-install:
	@cd /tmp && if env -u PYTHONPATH $(CURDIR)/$(PY) -c "import ctgate" 2>/dev/null; then \
		echo "ctgate importable from a fresh shell"; \
	else \
		echo "NOTE: the editable install is not visible to Python (hidden .pth file: is the repo in"; \
		echo "an iCloud-synced folder? Don't keep it there). scripts/ still work; run the ctgate"; \
		echo "command as PYTHONPATH=src .venv/bin/ctgate ... until the clone is moved."; \
	fi

demo:
	$(CTGATE) manifest build --dataset totalseg --max-cases $(DEMO_N) --run $(RUN) --out manifests/demo$(DEMO_N).csv --ledger $(DEMO_LEDGER)
	$(CTGATE) gate declare --run-id $(RUN) --actor "$(ACTOR)" --ledger $(DEMO_LEDGER)
	$(CTGATE) qc --run $(RUN) --ledger $(DEMO_LEDGER)
	$(CTGATE) predict --run $(RUN) --model totalseg --ledger $(DEMO_LEDGER)
	$(CTGATE) evaluate --run $(RUN) --ledger $(DEMO_LEDGER)
	-$(CTGATE) gate check --run $(RUN) --ledger $(DEMO_LEDGER)
	$(CTGATE) report --run $(RUN) --ledger $(DEMO_LEDGER)
	@echo "Report: runs/$(RUN)/report.html"

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests scripts
	$(PY) -m ruff format --check src tests scripts
