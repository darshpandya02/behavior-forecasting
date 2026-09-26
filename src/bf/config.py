"""Shared constants. Every script reads its settings from here so a run is fully determined by this file."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
ARTIFACTS = ROOT / "artifacts"      # tokens, predictions, checkpoints (not committed)
RESULTS = ROOT / "results"          # small JSON/Markdown/PNG outputs (committed)
WEB_DATA = ROOT / "web" / "data"    # JSON consumed by the static dashboard (committed)

SEED = 0
SEEDS = (0, 1, 2)
TORCH_THREADS = 4
TZ = "America/Los_Angeles"          # all participants were in San Diego; checked against the dataset's time_of_day flags

# Tokenization
SLOT_MINUTES = 30
SLOTS_PER_DAY = 24 * 60 // SLOT_MINUTES
MIN_MINUTES_PER_SLOT = 3            # a slot with fewer recorded minutes counts as missing
ACC_STILL = 0.005                   # per-minute std of accelerometer magnitude (g); below = phone at rest
ACC_ACTIVE = 0.05                   # above = walking or other whole-body movement
ACTIVE_FRAC = 0.25                  # slot is "active" if at least this share of its minutes is active
STILL_FRAC = 0.5                    # otherwise "still" if at least this share is at rest
PLACE_EPS_M = 150.0                 # DBSCAN radius for significant places
PLACE_MIN_MINUTES = 15              # DBSCAN min_samples (one GPS fix per recorded minute)

# Forecasting task
CONTEXT = SLOTS_PER_DAY             # N = 1 day of history (48 slots)
HORIZON = 6                         # K = next 6 slots (3 hours)
MIN_CONTEXT_OBSERVED = 6            # skip anchors whose history is almost empty

# Evaluation
N_FOLDS = 5
TEMPORAL_TEST_FRAC = 0.3            # last 30% of each user's observed slots are the per-user test period
BOOTSTRAP = 1000
MC_SAMPLES = 30
ECE_BINS = 15

DATASET_URLS = {
    "features_labels": (
        "http://extrasensory.ucsd.edu/data/primary_data_files/ExtraSensory.per_uuid_features_labels.zip",
        "412d307bdf54a60dff81a705c2f25833889a46dca64a184e3b588ad99c69cb56",
    ),
    "absolute_location": (
        "http://extrasensory.ucsd.edu/data/additional_data_files/ExtraSensory.per_uuid_absolute_location.zip",
        "09d06c2bf1f69d306b2e529d50d5fe2c8c5d56a832ddd3b64c8ee3e4908b750e",
    ),
}
