"""Central paths and constants. Everything tunable lives here so it is easy to find and explain."""
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BACKEND_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"             # OpenF1 HTTP response cache (git-ignored)
RAW_LAPS_DIR = DATA_DIR / "raw" / "laps"    # one parquet per session, written by build_dataset.py
PROCESSED_DIR = DATA_DIR / "processed"      # cleaned modelling tables
MODELS_DIR = BACKEND_DIR / "models"         # trained model artifacts + metrics.json

for _d in (CACHE_DIR, RAW_LAPS_DIR, PROCESSED_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Frontend dev server origins allowed by CORS.
CORS_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]

# --- Fuel correction -------------------------------------------------------
# Lap time falls as fuel burns off. A common rule of thumb is ~0.03 s per kg.
# We don't know each car's exact fuel load, so we assume the car starts with
# START_FUEL_KG and burns it evenly over the race distance.
START_FUEL_KG = 100.0
FUEL_EFFECT_S_PER_KG = 0.03

# Dry compounds only. Inters/wets are excluded from the degradation model.
DRY_COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]
