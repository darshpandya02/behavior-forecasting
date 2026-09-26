# Full pipeline: download -> tokens -> forecasting experiments -> evaluation -> anomaly study -> dashboard JSON.
# Seeds and every setting live in src/bf/config.py. `make all` takes about 1 hour on an Apple M-series laptop.
.PHONY: all data tokens experiment evaluate anomaly export test serve

all: data tokens experiment evaluate anomaly export

data:
	uv run python -m bf.data

tokens:
	uv run python -m bf.tokenize

experiment:
	uv run python -m bf.experiment cross_user temporal context

evaluate:
	uv run python -m bf.evaluate

anomaly:
	uv run python -m bf.anomaly

export:
	uv run python -m bf.export

test:
	BF_DEVICE=cpu uv run pytest -q

serve:
	cd web && python3 -m http.server 8000
