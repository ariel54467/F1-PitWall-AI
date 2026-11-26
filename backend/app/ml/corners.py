"""Corner segmentation and per-corner driving features.

A lap is resampled onto a fixed distance grid (every 5 m) so two laps can be compared point by
point. The lap is then cut into one segment per corner (or corner complex like a chicane).
For each segment we measure *how* the driver took it: where they braked, how much speed they
carried, when they picked up the throttle, and how long it took.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GRID_STEP_M = 5.0
MERGE_GAP_M = 120.0          # corners closer than this are treated as one complex (e.g. chicanes)
THROTTLE_ON_PCT = 20.0
FULL_THROTTLE_PCT = 95.0
COAST_THROTTLE_PCT = 10.0

FEATURE_NAMES = {
    "brake_point": "Braking point (m before corner)",
    "entry_speed": "Entry speed (km/h)",
    "min_speed": "Minimum speed (km/h)",
    "throttle_on": "Throttle pick-up (m after corner)",
    "full_throttle": "Full throttle (m after corner)",
    "coast": "Coasting distance (m)",
    "exit_speed": "Exit speed (km/h)",
}
DELTA_FEATURES = [f"d_{k}" for k in FEATURE_NAMES]
CONTEXT_FEATURES = ["ref_min_speed", "ref_entry_speed", "seg_length"]
MODEL_FEATURES = DELTA_FEATURES + CONTEXT_FEATURES
TARGET = "d_seg_time"


# --------------------------------------------------------------------------- resampling
def prepare_lap(tel: pd.DataFrame, ref_length: float | None = None, step: float = GRID_STEP_M) -> pd.DataFrame:
    """Resample telemetry onto a uniform distance grid.

    If ref_length is given, distance is rescaled so this lap is exactly as long as the reference
    lap. Different racing lines and sensor noise make raw lap distances differ by a few metres,
    which would otherwise misalign corners.
    """
    t = tel.sort_values("Distance").drop_duplicates("Distance")
    t = t[t["Distance"].notna()]
    dist = t["Distance"].to_numpy(dtype=float)
    dist = dist - dist[0]
    if ref_length:
        dist = dist * (ref_length / dist[-1])
    length = ref_length or dist[-1]
    grid = np.arange(0.0, length + 1e-9, step)
    out = {"Distance": grid}
    for col in ("Time", "Speed", "Throttle", "X", "Y"):
        if col in t:
            out[col] = np.interp(grid, dist, t[col].to_numpy(dtype=float))
    out["Brake"] = np.interp(grid, dist, t["Brake"].astype(float).to_numpy()) >= 0.5
    if "Time" in out:
        out["Time"] = out["Time"] - out["Time"][0]
    return pd.DataFrame(out)


def delta_trace(user: pd.DataFrame, ref: pd.DataFrame) -> np.ndarray:
    """Cumulative time gap user - ref along the lap (positive = user slower). Same grid required."""
    n = min(len(user), len(ref))
    return user["Time"].to_numpy()[:n] - ref["Time"].to_numpy()[:n]


# --------------------------------------------------------------------------- segmentation
def group_corners(corners: pd.DataFrame, merge_gap: float = MERGE_GAP_M) -> list[dict]:
    """Merge corners that are very close together into complexes like 'T1-T2'."""
    c = corners.sort_values("Distance").reset_index(drop=True)
    groups: list[dict] = []
    for _, row in c.iterrows():
        label = f"T{int(row['Number'])}{row['Letter'] if isinstance(row['Letter'], str) else ''}"
        d = float(row["Distance"])
        if groups and d - groups[-1]["end"] < merge_gap:
            groups[-1]["end"] = d
            groups[-1]["labels"].append(label)
        else:
            groups.append({"start": d, "end": d, "labels": [label],
                           "x": float(row["X"]), "y": float(row["Y"])})
    for g in groups:
        g["label"] = g["labels"][0] if len(g["labels"]) == 1 else f"{g['labels'][0]}-{g['labels'][-1]}"
    return groups


def segment_bounds(groups: list[dict], lap_length: float) -> list[tuple[float, float]]:
    """Each segment runs from halfway along the previous straight to halfway along the next one."""
    cuts = [0.0]
    for a, b in zip(groups[:-1], groups[1:]):
        cuts.append((a["end"] + b["start"]) / 2)
    cuts.append(lap_length)
    return list(zip(cuts[:-1], cuts[1:]))


# --------------------------------------------------------------------------- features
def _first(dist: np.ndarray, mask: np.ndarray, default: float) -> float:
    idx = np.flatnonzero(mask)
    return float(dist[idx[0]]) if len(idx) else default


def segment_features(lap: pd.DataFrame, group: dict, bounds: tuple[float, float]) -> dict:
    s0, s1 = bounds
    seg = lap[(lap["Distance"] >= s0) & (lap["Distance"] <= s1)]
    d = seg["Distance"].to_numpy()
    v = seg["Speed"].to_numpy()
    thr = seg["Throttle"].to_numpy()
    brk = seg["Brake"].to_numpy()
    marker = group["start"]

    # Minimum speed is searched around the corner itself, not along the whole segment.
    apex_zone = (d >= group["start"] - 60) & (d <= group["end"] + 60)
    if not apex_zone.any():
        apex_zone = np.ones_like(d, dtype=bool)
    i_min = np.flatnonzero(apex_zone)[np.argmin(v[apex_zone])]
    d_min = d[i_min]

    before = d <= d_min
    entry_speed = float(v[before].max())
    # Braking point = start of the last braking run before the apex.
    brake_idx = np.flatnonzero(brk & before)
    if len(brake_idx):
        run_start = brake_idx[-1]
        while run_start > 0 and (brk[run_start - 1] or (run_start > 1 and brk[run_start - 2])):
            run_start -= 1
        brake_point = marker - d[run_start]
    else:
        brake_point = 0.0  # no braking at all (flat or lift only)

    after = d >= d_min
    throttle_on = _first(d, after & (thr >= THROTTLE_ON_PCT), s1) - marker
    full_throttle = _first(d, after & (thr >= FULL_THROTTLE_PCT), s1) - marker
    coast = float(((thr < COAST_THROTTLE_PCT) & ~brk).sum() * GRID_STEP_M)

    t = lap["Time"].to_numpy()
    dist_all = lap["Distance"].to_numpy()
    seg_time = float(np.interp(s1, dist_all, t) - np.interp(s0, dist_all, t))
    return {
        "corner": group["label"], "start": s0, "end": s1, "marker": marker,
        "seg_time": seg_time, "seg_length": s1 - s0,
        "brake_point": brake_point, "entry_speed": entry_speed, "min_speed": float(v[i_min]),
        "throttle_on": throttle_on, "full_throttle": full_throttle, "coast": coast,
        "exit_speed": float(v[-1]),
    }


def lap_corner_table(lap: pd.DataFrame, groups: list[dict], bounds: list[tuple[float, float]]) -> pd.DataFrame:
    return pd.DataFrame([segment_features(lap, g, b) for g, b in zip(groups, bounds)])


def corner_deltas(user_tbl: pd.DataFrame, ref_tbl: pd.DataFrame) -> pd.DataFrame:
    """Model input: how this lap differs from the reference lap, corner by corner."""
    out = pd.DataFrame({"corner": ref_tbl["corner"], "start": ref_tbl["start"], "end": ref_tbl["end"]})
    for k in FEATURE_NAMES:
        out[f"d_{k}"] = user_tbl[k].to_numpy() - ref_tbl[k].to_numpy()
    out["ref_min_speed"] = ref_tbl["min_speed"]
    out["ref_entry_speed"] = ref_tbl["entry_speed"]
    out["seg_length"] = ref_tbl["seg_length"]
    out[TARGET] = user_tbl["seg_time"].to_numpy() - ref_tbl["seg_time"].to_numpy()
    return out


def lap_summary(lap: pd.DataFrame) -> dict:
    thr, brk = lap["Throttle"].to_numpy(), lap["Brake"].to_numpy()
    n = len(lap)
    brake_events = int(((brk[1:]) & ~brk[:-1]).sum())
    return {
        "lap_time": float(lap["Time"].iloc[-1]),
        "full_throttle_pct": round(100 * float((thr >= FULL_THROTTLE_PCT).sum()) / n, 1),
        "braking_pct": round(100 * float(brk.sum()) / n, 1),
        "coasting_pct": round(100 * float(((thr < COAST_THROTTLE_PCT) & ~brk).sum()) / n, 1),
        "top_speed": round(float(lap["Speed"].max()), 1),
        "avg_speed": round(float(lap["Speed"].mean()), 1),
        "brake_events": brake_events,
    }


# --------------------------------------------------------------------------- training rows
def session_corner_rows(session, laps_per_driver: int = 3, max_drivers: int = 10) -> pd.DataFrame:
    """Corner-delta rows for the quickest laps of every driver vs the session's fastest lap."""
    from app.data import loader

    fastest = loader.pick_lap(session)
    ref_lap = prepare_lap(loader.lap_telemetry(session, fastest))
    ref_len = float(ref_lap["Distance"].iloc[-1])
    groups = group_corners(loader.circuit_corners(session, ref_lap))
    bounds = segment_bounds(groups, ref_len)
    ref_tbl = lap_corner_table(ref_lap, groups, bounds)

    valid = loader.valid_laps(session)
    quick = valid[valid["LapTime_s"] <= 1.07 * fastest["LapTime_s"]]  # push laps only
    order = quick.groupby("Driver")["LapTime_s"].min().sort_values().index[:max_drivers]
    rows = []
    for drv in order:
        for _, lap in quick[quick["Driver"] == drv].nsmallest(laps_per_driver, "LapTime_s").iterrows():
            try:
                user = prepare_lap(loader.lap_telemetry(session, lap), ref_length=ref_len)
                tbl = corner_deltas(lap_corner_table(user, groups, bounds), ref_tbl)
            except Exception:
                continue
            rows.append(tbl.assign(Driver=drv, LapNumber=int(lap["LapNumber"]), LapTime_s=float(lap["LapTime_s"])))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
