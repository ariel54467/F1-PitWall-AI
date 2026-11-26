"""Tyre degradation + strategy endpoints."""
from __future__ import annotations

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from scipy.stats import theilslopes

from app.config import DRY_COMPOUNDS, FUEL_EFFECT_S_PER_KG
from app.data import features, loader
from app.data.schemas import DegradationRequest, StrategyRequest
from app.data.uploads import UploadError, parse_stints
from app.ml import strategy as S
from app.ml.tyre_model import TyreModel, find_cliff
from app.services import session_or_404, to_records, tyre_model

router = APIRouter(prefix="/tyres", tags=["tyres"])
DEFAULT_PIT_LOSS = 22.0


@router.get("/meta")
def meta():
    tm = tyre_model()
    circuits = []
    for name in tm.categories["Circuit"]:
        info = tm.circuits.get(name, {})
        circuits.append({"name": name, "total_laps": info.get("TotalLaps"),
                         "track_temp": info.get("TrackTemp"), "air_temp": info.get("AirTemp"),
                         "pit_loss": tm.pit_loss.get(name)})
    return {"circuits": circuits, "compounds": DRY_COMPOUNDS, "metrics": tm.metrics}


def _curves(tm: TyreModel, circuit, season, track_temp, air_temp, max_life, deg_scale=None):
    out = {}
    for comp in DRY_COMPOUNDS:
        curve = tm.curve(circuit, comp, season, track_temp, air_temp, max_life)
        if deg_scale and comp in deg_scale:
            curve = curve[0] + (curve - curve[0]) * deg_scale[comp]
        out[comp] = curve
    return out


@router.post("/degradation")
def degradation(req: DegradationRequest):
    tm = tyre_model()
    curves = _curves(tm, req.circuit, req.season, req.track_temp, req.air_temp, req.max_life)
    return {
        "circuit_known": req.circuit in tm.categories["Circuit"],
        "curves": {c: [round(float(v), 3) for v in curve] for c, curve in curves.items()},
        "stint_cap": {c: tm.stint_cap(req.circuit, c) for c in DRY_COMPOUNDS},
        "cliff": {c: find_cliff(curve) for c, curve in curves.items()},
    }


def _scaled(grid: np.ndarray, scale: float | None) -> np.ndarray:
    """Apply a personal degradation multiplier: keep each stint's first-lap level, scale the rise."""
    if not scale:
        return grid
    return grid[:, :1] + (grid - grid[:, :1]) * scale


def build_cost_model(tm: TyreModel, req: StrategyRequest, current: S.CurrentState | None) -> S.CostModel:
    n = req.total_laps
    starts = np.arange(1, n + 1)
    args = (req.circuit, req.season, req.track_temp, req.air_temp, n)
    scale = req.deg_scale or {}
    tables = {}
    for comp in dict.fromkeys(req.compounds + ([current.compound] if current else [])):
        cap = min(tm.stint_cap(req.circuit, comp), n)
        grid = _scaled(tm.lap_grid(req.circuit, comp, *args[1:], starts=starts, max_age=cap), scale.get(comp))
        tables[comp] = S.cost_table(grid, n, starts, cap)
    row = None
    if current:
        start = current.laps_completed + 1
        remaining = n - start + 1
        trusted = max(tm.stint_cap(req.circuit, current.compound), current.tyre_age + 3) - current.tyre_age
        k = max(0, min(trusted, remaining))
        row = np.full(remaining + 1, S.INF)
        row[0] = 0.0
        if k:
            g = tm.lap_grid(req.circuit, current.compound, *args[1:], starts=np.array([start]), max_age=k,
                            age0=current.tyre_age)
            row[1:k + 1] = np.cumsum(_scaled(g, scale.get(current.compound))[0])
    return S.CostModel(tables, n, row)


def run_strategy(tm: TyreModel, req: StrategyRequest) -> dict:
    current = S.CurrentState(req.current.laps_completed, req.current.compound, req.current.tyre_age,
                             tuple(req.current.used_compounds)) if req.current else None
    if current and current.laps_completed >= req.total_laps:
        raise HTTPException(400, "laps_completed must be smaller than total_laps")
    cm = build_cost_model(tm, req, current)
    pit_loss = req.pit_loss or tm.pit_loss.get(req.circuit, DEFAULT_PIT_LOSS)
    strategies = S.enumerate_strategies(cm, pit_loss, req.max_stops, current=current)
    windows = S.pit_windows(strategies[0], cm, pit_loss, req.window_tolerance, current) if strategies else []
    return {"pit_loss": pit_loss, "strategies": strategies, "windows": windows,
            "recommendations": S.recommendation_text(strategies, windows, current),
            "circuit_known": req.circuit in tm.categories["Circuit"]}


@router.post("/strategy")
def strategy(req: StrategyRequest):
    return run_strategy(tyre_model(), req)


@router.get("/race/{year}/{rnd}")
def race(year: int, rnd: int):
    """A real race: its parameters, what drivers actually did, and what the model recommends."""
    tm = tyre_model()
    s = session_or_404(year, rnd, "R", telemetry=False)
    circuit = s.event["Location"]
    raw = loader.session_laps_frame(s, year, rnd, circuit, "R")
    if raw.empty:
        raise HTTPException(404, "No lap data for this race")
    total = int(raw["TotalLaps"].max())
    measured = features.pit_loss_by_circuit(raw)
    pit_loss = float(measured["PitLoss"].iloc[0]) if len(measured) else tm.pit_loss.get(circuit, DEFAULT_PIT_LOSS)
    status = raw.groupby("LapNumber")["TrackStatus"].agg(lambda s: "".join(sorted(set("".join(map(str, s))))))
    neutralised = [int(l) for l, st in status.items() if any(c in st for c in "4567")]
    params = {"circuit": circuit, "season": year, "total_laps": total,
              "track_temp": round(float(raw["TrackTemp"].median()), 1),
              "air_temp": round(float(raw["AirTemp"].median()), 1), "pit_loss": pit_loss}
    rec = run_strategy(tm, StrategyRequest(**params))
    return {"event": s.event["EventName"], "params": params, "neutralised_laps": neutralised,
            "wet": bool(raw["Rainfall"].fillna(False).astype(bool).any()),
            "actual": features.actual_strategies(raw), "recommended": rec}


@router.post("/stints")
async def stints(file: UploadFile = File(...), circuit: str = Form(...), season: int = Form(2025),
                 track_temp: float = Form(35.0), air_temp: float = Form(25.0),
                 total_laps: int | None = Form(None)):
    """Your own stints: measured degradation vs what the model expects, then a personalised strategy."""
    tm = tyre_model()
    try:
        df, warnings = parse_stints(await file.read())
    except UploadError as exc:
        raise HTTPException(422, {"errors": exc.errors}) from exc
    total = total_laps or int(df["Lap"].max())
    df["FuelCorrected"] = df["LapTime"] - FUEL_EFFECT_S_PER_KG * features.fuel_remaining_kg(df["Lap"], total)

    results, ratios = [], {}
    if "Green" in df:  # optional column: 1 for green-flag laps, 0 for SC/VSC/yellow
        df = df[df["Green"].astype(str).str.lower().isin(["1", "true", "yes"])]
    for stint, g in df.groupby("Stint"):
        g = g[g["TyreLife"] > g["TyreLife"].min()]           # drop the out-lap
        g = g[g["LapTime"] <= 1.07 * g["LapTime"].median()]   # drop traffic/mistakes
        if len(g) < 4:
            continue
        comp = g["Compound"].iloc[0]
        slope = float(theilslopes(g["FuelCorrected"], g["TyreLife"])[0])  # robust to outliers
        lives = g["TyreLife"].astype(int).to_numpy()
        curve = tm.curve(circuit, comp, season, track_temp, air_temp, int(lives.max()) + 1)
        model_slope = float(np.polyfit(lives, curve[lives - 1], 1)[0])
        ratio = slope / model_slope if model_slope > 0.005 else None
        if ratio is not None:
            ratios.setdefault(comp, []).append(ratio)
        if ratio is None:
            verdict = "Model expects almost no degradation here; compare lap-time trend directly."
        elif ratio > 1.3:
            verdict = (f"Degrading {ratio - 1:.0%} faster than typical. Look for wheelspin out of slow "
                       "corners and sliding in long corners; manage the tyre or plan an earlier stop.")
        elif ratio < 0.7:
            verdict = f"Degrading {1 - ratio:.0%} slower than typical. You can extend this compound."
        else:
            verdict = "Degradation in line with typical for this track."
        results.append({"stint": int(stint), "compound": comp, "laps": int(len(g)),
                        "start_lap": int(g["Lap"].min()), "end_lap": int(g["Lap"].max()),
                        "slope_s_per_lap": round(slope, 3), "model_slope_s_per_lap": round(model_slope, 3),
                        "ratio": None if ratio is None else round(ratio, 2), "verdict": verdict})

    scale = {c: float(np.clip(np.median(r), 0.3, 3.0)) for c, r in ratios.items()}
    if scale:  # a driver/car that is hard on one compound is hard on all: fill unseen ones with the median
        typical = float(np.median(list(scale.values())))
        scale = {c: round(scale.get(c, typical), 3) for c in DRY_COMPOUNDS}
    personal = run_strategy(tm, StrategyRequest(circuit=circuit, season=season, track_temp=track_temp,
                                                air_temp=air_temp, total_laps=max(total, 10),
                                                deg_scale=scale)) if scale else None
    points = to_records(df[["Lap", "Stint", "Compound", "TyreLife", "LapTime", "FuelCorrected"]])
    return {"warnings": warnings, "stints": results, "deg_scale": scale, "points": points,
            "personal_strategy": personal}
