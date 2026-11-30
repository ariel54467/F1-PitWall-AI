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
SIM_MATERIAL_S = 0.5   # expected-time differences smaller than this don't change the advice


def sc_model(tm: TyreModel, circuit: str) -> S.SafetyCarModel | None:
    """The circuit's safety-car history (all circuits' if it has none), or None for a model saved
    before safety cars were measured."""
    st = getattr(tm, "sc_stats", None) or {}
    if not st.get("cheap") or not st.get("pooled"):
        return None
    c = st["circuits"].get(circuit, st["pooled"])
    return S.SafetyCarModel(lap1=c["lap1"], per_lap=c["per_lap"], vsc_share=st["vsc_share"], durations=st["durations"],
                            cheap=st["cheap"], cheap_laps=st.get("cheap_laps", 2), chance_any=c["any"])


def sc_pit_loss(tm: TyreModel, pit_loss: float) -> float | None:
    """What a stop costs in the first laps of a safety car (measured as a share of green)."""
    ratio = (getattr(tm, "sc_stats", None) or {}).get("cheap", {}).get("SC")
    return round(ratio * pit_loss, 1) if ratio else None


@router.get("/meta")
def meta():
    tm = tyre_model()
    circuits = []
    for name in tm.categories["Circuit"]:
        info = tm.circuits.get(name, {})
        pit = tm.pit_loss.get(name)
        sc = sc_model(tm, name)
        circuits.append({"name": name, "total_laps": info.get("TotalLaps"),
                         "track_temp": info.get("TrackTemp"), "air_temp": info.get("AirTemp"),
                         "pit_loss": pit, "sc_pit_loss": sc_pit_loss(tm, pit) if pit else None,
                         "sc_chance": sc.chance_any if sc else None})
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
    bands = {}
    for c in DRY_COMPOUNDS:
        b = tm.band(req.circuit, c, req.season, req.track_temp, req.air_temp, req.max_life)
        if b is not None:
            bands[c] = {"lo": [round(float(v), 3) for v in b[0]], "hi": [round(float(v), 3) for v in b[1]]}
    return {
        "circuit_known": req.circuit in tm.categories["Circuit"],
        "curves": {c: [round(float(v), 3) for v in curve] for c, curve in curves.items()},
        "stint_cap": {c: tm.stint_cap(req.circuit, c) for c in DRY_COMPOUNDS},
        "cliff": {c: find_cliff(curve) for c, curve in curves.items()},
        "bands": bands or None,
    }


def _scaled(grid: np.ndarray, scale: float | None) -> np.ndarray:
    """Apply a personal degradation multiplier: keep each stint's first-lap level, scale the rise."""
    if not scale:
        return grid
    return grid[:, :1] + (grid - grid[:, :1]) * scale


def _extended(grid: np.ndarray, cap: int) -> np.ndarray:
    """Predictions past the stint cap, continued at the average rate of the last 5 trusted laps.
    Trees go flat beyond their data, which would make over-long stints look free. Used only to
    score real strategies that ran longer than the cap, never to plan."""
    out = grid.copy()
    if cap < grid.shape[1]:
        slope = np.maximum(0.0, np.diff(grid[:, max(0, cap - 6):cap], axis=1).mean(axis=1, keepdims=True))
        out[:, cap:] = grid[:, cap - 1:cap] + slope * np.arange(1, grid.shape[1] - cap + 1)
    return out


def build_cost_model(tm: TyreModel, req: StrategyRequest, current: S.CurrentState | None,
                     pit_loss: float = DEFAULT_PIT_LOSS, sc_loss: float | None = None,
                     undercut: float | None = None, extend: bool = False,
                     stint_limits: dict[str, int] | None = None, current_limit: int | None = None) -> S.CostModel:
    """Cost tables for every compound (and the current tyre in live mode). extend=True allows
    stints past the caps, with degradation extrapolated (for scoring real strategies).
    stint_limits caps the length of a new set of a compound, and current_limit how many more laps
    the current set may run (the live engineer measures both from the game's tyre wear)."""
    n = req.total_laps
    starts = np.arange(1, n + 1)
    args = (req.circuit, req.season, req.track_temp, req.air_temp, n)
    scale = req.deg_scale or {}
    tables, deficits = {}, {}
    for comp in dict.fromkeys(req.compounds + ([current.compound] if current else [])):
        cap = min(tm.stint_cap(req.circuit, comp), n)
        if stint_limits and comp in stint_limits and not extend:
            cap = max(1, min(cap, int(stint_limits[comp])))
        if extend:
            grid = _extended(tm.lap_grid(req.circuit, comp, *args[1:], starts=starts, max_age=n), cap)
            cap = n
        else:
            grid = tm.lap_grid(req.circuit, comp, *args[1:], starts=starts, max_age=cap)
        grid = _scaled(grid, scale.get(comp))
        tables[comp] = S.cost_table(grid, n, starts, cap)
        deficits[comp] = S.deficit_table(grid, n, starts, cap)
    row = cur_def = None
    if current:
        start = current.laps_completed + 1
        remaining = n - start + 1
        trusted = max(tm.stint_cap(req.circuit, current.compound), current.tyre_age + 3) - current.tyre_age
        k = max(0, min(trusted, remaining))
        if current_limit is not None:
            k = min(k, max(0, int(current_limit)))
        row = np.full(remaining + 1, S.INF)
        row[0] = 0.0
        cur_def = np.zeros(remaining + 1)
        if k:
            g = _scaled(tm.lap_grid(req.circuit, current.compound, *args[1:], starts=np.array([start]), max_age=k,
                                    age0=current.tyre_age), scale.get(current.compound))[0]
            row[1:k + 1] = np.cumsum(g)
            # vs a new set of the same compound on each of those laps (see strategy.deficit_table)
            fresh = tm.lap_grid(req.circuit, current.compound, *args[1:], starts=np.arange(start, start + k), max_age=1)[:, 0]
            cur_def[1:k + 1] = np.maximum(0.0, g - fresh)
        if current.sc_now and sc_loss is not None:
            row[0] = -(pit_loss - sc_loss)                   # boxing now costs only the safety-car pit loss
    weight = getattr(tm, "undercut", 0.0) if undercut is None else undercut
    return S.CostModel(tables, n, row, deficits, cur_def, weight)


def run_strategy(tm: TyreModel, req: StrategyRequest, undercut: float | None = None, simulate: bool = True,
                 min_stint: int | None = None, stint_limits: dict[str, int] | None = None,
                 current_limit: int | None = None) -> dict:
    min_stint = min_stint or getattr(tm, "min_stint", 3)
    current = S.CurrentState(req.current.laps_completed, req.current.compound, req.current.tyre_age,
                             tuple(req.current.used_compounds), req.current.sc_now) if req.current else None
    if current and current.laps_completed >= req.total_laps:
        raise HTTPException(400, "laps_completed must be smaller than total_laps")
    pit_loss = req.pit_loss or tm.pit_loss.get(req.circuit, DEFAULT_PIT_LOSS)
    sc_loss = sc_pit_loss(tm, pit_loss)
    cm = build_cost_model(tm, req, current, pit_loss, sc_loss, undercut,
                          stint_limits=stint_limits, current_limit=current_limit)
    strategies = S.enumerate_strategies(cm, pit_loss, req.max_stops, min_stint=min_stint, current=current)
    windows = S.pit_windows(strategies[0], cm, pit_loss, req.window_tolerance, current, min_stint) if strategies else []
    recs = S.recommendation_text(strategies, windows, current)
    if current and current.sc_now:
        recs.insert(0, f"Safety car out: a stop this lap costs about {sc_loss or pit_loss / 2:.0f} s instead of {pit_loss:.0f} s.")
    sim = None
    model = sc_model(tm, req.circuit) if simulate and not current and strategies else None
    if model:
        sim = S.simulate_safety_cars(cm, S.distinct_plans(strategies), pit_loss, model, min_stint=min_stint)
        sim["note"] = (f"Safety cars and VSCs are drawn from {req.circuit}'s races (blended with the all-track average): "
                       f"{model.lap1:.0%} chance on lap 1, {model.per_lap:.1%} per lap after. Each plan reacts like a "
                       f"pit wall: it boxes in the first {model.cheap_laps} laps of one if a stop is due and that pays "
                       f"(a stop then costs about {model.cheap['SC']:.0%} of a normal one under a safety car).")
        top, best = sim["plans"][0], strategies[0]
        mine = next((p for p in sim["plans"] if (p["stops"], p["pit_laps"]) == (best["stops"], best["pit_laps"])), None)
        gap = mine["expected_gap"] if mine else None
        if gap is not None and gap < SIM_MATERIAL_S:
            recs.append(f"Safety cars don't change the call: over {sim['races']:,} simulated races this plan's expected time is "
                        + ("the best." if gap == 0 else f"within {gap:.1f} s of the best (too close to matter)."))
        else:
            laps = ", ".join(map(str, top["pit_laps"]))
            recs.append(f"Allowing for safety cars ({model.chance_any:.0%} of races here have one), {' → '.join(top['sequence'])} "
                        f"stopping on lap {laps} is {gap:.1f} s faster on average: it is better placed to take a cheap stop.")
    return {"pit_loss": pit_loss, "sc_pit_loss": sc_loss, "strategies": strategies, "windows": windows,
            "recommendations": recs, "circuit_known": req.circuit in tm.categories["Circuit"],
            "simulation": sim, "undercut": cm.undercut}


def score_actual(tm: TyreModel, req: StrategyRequest, actual: list[dict], events: list[tuple[int, int, str]],
                 pit_loss: float, best: dict) -> None:
    """Add model_cost / model_gap / note / sc_stops to each finisher's actual strategy (in place).

    The model's own plan is raced through the same safety cars (reacting as in the simulation),
    so both sides of the comparison get the same chances of a cheap stop."""
    sc = sc_model(tm, req.circuit)
    cm = build_cost_model(tm, req, None, pit_loss, extend=True)
    cheap_laps = sc.cheap_laps if sc else 2
    ratio = sc.cheap if sc else {}
    plan_lengths = [s["laps"] for s in best["stints"]]
    model_cost = (S._race_plan(best["sequence"], plan_lengths, 1, events, cm, pit_loss, sc, 3)
                  if sc and events else S.plan_cost(best["sequence"], plan_lengths, cm, pit_loss))
    for a in actual:
        stints = a["stints"]
        seq = [s["compound"] for s in stints]
        if any(c in ("INTERMEDIATE", "WET") for c in seq):
            a["note"] = "Used wet-weather tyres: not scored"
            continue
        if not stints or any(c not in DRY_COMPOUNDS for c in seq) or not a.get("finish_position") \
                or stints[-1]["end_lap"] < req.total_laps - 1 or stints[0]["start_lap"] != 1 \
                or any(b["start_lap"] != x["end_lap"] + 1 for x, b in zip(stints, stints[1:])):
            a["note"] = "Incomplete stint data: not scored"
            continue
        lengths = [s["end_lap"] - s["start_lap"] + 1 for s in stints]
        lengths[-1] += req.total_laps - stints[-1]["end_lap"]          # lapped cars: run to the flag
        losses, cheap_stops = [], 0
        for s in stints[:-1]:
            e = next((e for e in events if e[0] <= s["end_lap"] < e[0] + cheap_laps), None)
            losses.append(ratio.get(e[2], 1.0) * pit_loss if e and ratio else pit_loss)
            cheap_stops += bool(e and ratio)
        cost = S.plan_cost(seq, lengths, cm, pit_loss, 1, losses)
        if cost >= S.INF / 2:
            a["note"] = "Outside the model's range: not scored"
            continue
        a["model_cost"] = round(cost, 1)
        a["model_gap"] = round(cost - model_cost, 1)
        a["sc_stops"] = cheap_stops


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
    req = StrategyRequest(**params)
    rec = run_strategy(tm, req)
    actual = features.actual_strategies(raw)
    if rec["strategies"]:
        events = [(e["start"], e["laps"], "SC" if e["type"] == "RED" else e["type"]) for e in features.neutralisations(raw)]
        score_actual(tm, req, actual[:10], events, pit_loss, rec["strategies"][0])
    return {"event": s.event["EventName"], "params": params, "neutralised_laps": neutralised,
            "wet": bool(raw["Rainfall"].eq(True).any()), "actual": actual, "recommended": rec}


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

    if "Green" in df:  # optional column: 1 for green-flag laps, 0 for SC/VSC/yellow
        df = df[df["Green"].astype(str).str.lower().isin(["1", "true", "yes"])]
    results, scale = measure_degradation(tm, df, circuit, season, track_temp, air_temp)
    personal = run_strategy(tm, StrategyRequest(circuit=circuit, season=season, track_temp=track_temp,
                                                air_temp=air_temp, total_laps=max(total, 10),
                                                deg_scale=scale)) if scale else None
    points = to_records(df[["Lap", "Stint", "Compound", "TyreLife", "LapTime", "FuelCorrected"]])
    return {"warnings": warnings, "stints": results, "deg_scale": scale, "points": points,
            "personal_strategy": personal}


def measure_degradation(tm: TyreModel, df, circuit: str, season: int, track_temp: float, air_temp: float,
                        clip: tuple[float, float] = (0.3, 3.0)) -> tuple[list[dict], dict[str, float]]:
    """Each stint's degradation (robust Theil-Sen slope of FuelCorrected lap time on TyreLife)
    against what the model expects, and the per-compound multipliers that turn the model's
    curves into this driver's (unmeasured compounds get the median: a driver and car that are
    hard on one compound are hard on all). df: green-flag laps with Stint, Compound, TyreLife,
    Lap, LapTime and FuelCorrected."""
    results, ratios = [], {}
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

    scale = {c: float(np.clip(np.median(r), *clip)) for c, r in ratios.items()}
    if scale:  # a driver/car that is hard on one compound is hard on all: fill unseen ones with the median
        typical = float(np.median(list(scale.values())))
        scale = {c: round(scale.get(c, typical), 3) for c in DRY_COMPOUNDS}
    return results, scale
