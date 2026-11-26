"""Shared helpers for the API: lazily loaded models and lap preparation."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from fastapi import HTTPException

from app.data import loader
from app.ml import corners as C
from app.ml.corner_model import MODEL_PATH as CORNER_MODEL_PATH
from app.ml.corner_model import CornerModel
from app.ml.tyre_model import MODEL_PATH as TYRE_MODEL_PATH
from app.ml.tyre_model import TyreModel


@lru_cache(maxsize=1)
def _tyre_model(mtime: float) -> TyreModel:
    return TyreModel.load()


def tyre_model() -> TyreModel:
    if not TYRE_MODEL_PATH.exists():
        raise HTTPException(503, "Tyre model not trained yet. Run: python -m scripts.train_tyre_model")
    return _tyre_model(TYRE_MODEL_PATH.stat().st_mtime)  # reloads automatically after retraining


@lru_cache(maxsize=1)
def _corner_model(mtime: float) -> CornerModel | None:
    return CornerModel.load()


def corner_model() -> CornerModel | None:
    """None until scripts/train_corner_model.py has run (the coach then uses rule-based tips)."""
    if not CORNER_MODEL_PATH.exists():
        return None
    return _corner_model(CORNER_MODEL_PATH.stat().st_mtime)


def session_or_404(year: int, rnd: int, session: str, telemetry: bool = True) -> loader.Session:
    try:
        return loader.load_session(year, rnd, session, telemetry=telemetry)
    except Exception as exc:
        raise HTTPException(404, f"Could not load {year} round {rnd} {session}: {exc}") from exc


def lap_or_404(session: loader.Session, driver: str | None, lap: int | None) -> pd.Series:
    try:
        return loader.pick_lap(session, driver, lap)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


def telemetry_or_404(session: loader.Session, lap: pd.Series) -> pd.DataFrame:
    try:
        return loader.lap_telemetry(session, lap)
    except Exception as exc:
        raise HTTPException(404, f"Telemetry unavailable for {loader.lap_label(lap)}: {exc}") from exc


def corner_groups_for(session: loader.Session, ref_grid: pd.DataFrame) -> list[dict]:
    """Corner complexes positioned on the reference lap (empty list if unavailable)."""
    try:
        return C.group_corners(loader.circuit_corners(session, ref_grid))
    except Exception:
        return []


def to_records(df: pd.DataFrame, decimals: int = 3) -> list[dict]:
    """JSON-safe records (NaN -> None, numpy -> python)."""
    out = df.round(decimals).replace({np.nan: None})
    return out.to_dict(orient="records")
