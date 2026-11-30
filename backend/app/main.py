"""PitWall AI backend. Run with:  uvicorn app.main:app --reload  (from the backend folder)."""
import math
import os
import sys
import threading
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import services
from app.api import ers, live, sessions, telemetry, tyres, upload
from app.config import CORS_ORIGINS
from app.data import loader, openf1
from app.live.service import service as live_service
from app.ml.corner_model import MODEL_PATH as CORNER_MODEL_PATH
from app.ml.tyre_model import MODEL_PATH as TYRE_MODEL_PATH


def _finite(obj):
    """Replace NaN/inf with None, recursively. JSON has no NaN, so one stray missing value
    (a race without weather data, a lap without position samples) would otherwise be a 500."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    return obj


class SafeJSONResponse(JSONResponse):
    def render(self, content) -> bytes:
        return super().render(_finite(content))


def _warm_latest_weekend() -> None:
    """Download the latest race weekend's qualifying and race, so the first visitor to open
    them doesn't wait. Best effort: on any error the data is simply fetched on first use."""
    try:
        now = pd.Timestamp.now(tz="UTC")
        for year in (now.year, now.year - 1):
            ev = loader.get_events(year)
            done = ev[ev["Completed"]]
            if len(done):
                rnd = int(done["RoundNumber"].iloc[-1])
                for code in ("Q", "R"):
                    loader.load_session(year, rnd, code)
                return
    except Exception:
        pass


def start_warmup() -> None:
    """Off in tests and with PITWALL_WARM=0."""
    if os.environ.get("PITWALL_WARM", "1") != "0" and "pytest" not in sys.modules:
        threading.Thread(target=_warm_latest_weekend, name="warm-cache", daemon=True).start()


@asynccontextmanager
async def lifespan(_app):
    start_warmup()
    yield
    live_service.stop()   # free the game's UDP port


app = FastAPI(title="PitWall AI", version="1.0.0", default_response_class=SafeJSONResponse, lifespan=lifespan,
              description="F1 tyre strategy, driving coach and ERS optimiser built on OpenF1 data.")
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])

for module in (sessions, tyres, telemetry, ers, upload, live):
    app.include_router(module.router)


@app.get("/health")
def health():
    return {"status": "ok", "models": {"tyre": TYRE_MODEL_PATH.exists(), "corner": CORNER_MODEL_PATH.exists()}}


@app.get("/status")
def status():
    """What is being downloaded from OpenF1 right now (the UI shows it while a session loads)."""
    return {"openf1": openf1.activity()}


@app.get("/metrics")
def metrics():
    """Headline accuracy of the trained models (home page tiles)."""
    out = {}
    if TYRE_MODEL_PATH.exists():
        m = services.tyre_model().metrics
        cv, hold = m.get("cross_validation", {}), m.get("temporal_holdout", {})
        out["tyre"] = {"races": m.get("races"), "clean_laps": m.get("clean_laps"),
                       "mae_s": cv.get("lightgbm"), "mae_stint_avg_s": cv.get("lightgbm_binned"),
                       "holdout_mae_s": hold.get("lightgbm"), "holdout_season": hold.get("test_season"),
                       "backtest_dry": (m.get("strategy_backtest") or {}).get("dry_races")}
    corner = services.corner_model()
    if corner:
        out["corner"] = {k: corner.metrics.get(k) for k in ("mae_s", "r2", "baseline_median_mae_s", "rows", "sessions")}
    return out
