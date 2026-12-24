RESULTS = equilibrium quantal_response quantal_joint robust pressure first_mover

.PHONY: test reproduce report $(RESULTS)
test:
	python -m pytest -q
reproduce: $(RESULTS) ## rerun every result from the data file; add -j5 to run them side by side
	python scripts/report.py
quantal_joint: equilibrium
$(RESULTS):
	python scripts/$@.py
report: ## rebuild the summary and figures from results/
	python scripts/report.py
