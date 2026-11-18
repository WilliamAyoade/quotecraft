PYTHON ?= python
export PYTHONPATH := .

.PHONY: sizes data backtest results viz figure test

sizes:
	$(PYTHON) -u -m quotecraft.data.fetch --sizes

data:
	$(PYTHON) -u -m quotecraft.data.fetch $(if $(DAY),--day $(DAY),)

backtest:
	$(PYTHON) -u -m quotecraft.run

results:
	$(PYTHON) -u -m quotecraft.report

viz:
	$(PYTHON) -u -m quotecraft.viz.replay

figure:
	$(PYTHON) -u -m quotecraft.viz.pnl_breakdown
	$(PYTHON) -u -m quotecraft.viz.flow

test:
	$(PYTHON) -u -m pytest -q
