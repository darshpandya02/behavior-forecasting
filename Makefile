# Full pipeline: download -> tokens -> forecasting experiments -> evaluation -> anomaly study -> dashboard JSON.
# Seeds and every setting live in src/bf/config.py. `make all` takes about 1 hour on an Apple M-series laptop.
.PHONY: all data tokens train experiment evaluate anomaly export tune tune-sweep tune-eval tune-collect test serve

all: data tokens experiment evaluate anomaly export

data:
	uv run python -m bf.data

tokens:
	uv run python -m bf.tokenize

train: experiment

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

# Ray Tune sweeps nested in the cross-user CV, then retrain the best configs and score them on each
# fold's unseen participants. Writes results/tuning/. Override e.g. `make tune-sweep TRIALS=20 FOLDS=0 CPUS=4`.
TRIALS ?= 40
FOLDS ?= 0 1 2 3 4
MODELS ?= transformer tcn lstm
CPUS ?= 2
GPUS ?= 0.25
TUNE_FLAGS = --trials $(TRIALS) --cpus-per-trial $(CPUS) --gpus-per-trial $(GPUS)

tune: tune-sweep tune-eval

tune-sweep:
	uv run python -m bf.tune sweep $(TUNE_FLAGS) --folds $(FOLDS) --models $(MODELS)

tune-eval:
	uv run python -m bf.tune evaluate

tune-collect:
	uv run python -m bf.tune collect --trials $(TRIALS)
