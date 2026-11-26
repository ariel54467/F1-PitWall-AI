"""Corner segmentation and per-corner driving features.

A lap is resampled onto a fixed distance grid (every 5 m) so two laps can be compared point by
point. The lap is then cut into one segment per corner (or corner complex like a chicane).
For each segment we measure *how* the driver took it: where they braked, how much speed they
carried, when they picked up the throttle, and how long it took.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

GRID_STEP_M = 5.0
MERGE_GAP_M = 120.0          # corners closer than this are treated as one complex (e.g. chicanes)
THROTTLE_ON_PCT = 20.0
FULL_THROTTLE_PCT = 95.0
COAST_THROTTLE_PCT = 10.0
APEX_PROMINENCE_KMH = 3.0    # a dip in speed at least this deep is a real apex
APEX_SEARCH_M = 150.0        # ...searched this far either side of the corner marker(s)
MARKER_ZONE_M = 60.0         # "in the corner": minimum speed and throttle are measured this close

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
def _resample(t: pd.DataFrame, dist: np.ndarray, length: float, step: float) -> pd.DataFrame:
    """Interpolate the telemetry columns of `t` (sampled at distances `dist`) onto a 0..length grid."""
    grid = np.arange(0.0, length + 1e-9, step)
    out = {"Distance": grid}
    for col in ("Time", "Speed", "Throttle", "X", "Y"):
        if col in t:
            out[col] = np.interp(grid, dist, t[col].to_numpy(dtype=float))
    # BrakeFrac keeps the on/off flag's in-between values: where it is strictly between 0 and 1,
    # the brake changed state somewhere between two samples (used to refine braking points).
    out["BrakeFrac"] = np.interp(grid, dist, t["Brake"].astype(float).to_numpy())
    out["Brake"] = out["BrakeFrac"] >= 0.5
    if "Time" in out:
        out["Time"] = out["Time"] - out["Time"][0]
    return pd.DataFrame(out)


def _clean(tel: pd.DataFrame) -> pd.DataFrame:
    t = tel.sort_values("Distance").drop_duplicates("Distance")
    return t[t["Distance"].notna()]


def prepare_lap(tel: pd.DataFrame, ref_length: float | None = None, step: float = GRID_STEP_M) -> pd.DataFrame:
    """Resample telemetry onto a uniform distance grid that runs from the line to the line.

    If ref_length is given, distance is rescaled so this lap is exactly as long as the reference
    lap. Different racing lines and sensor noise make raw lap distances differ by a few metres,
    which would otherwise misalign corners. Otherwise the lap is rescaled to the nearest whole
    number of grid steps (a stretch under 0.05%), so the grid ends exactly on the finish line.
    Stopping at the last whole step instead would drop up to 5 m (~0.07 s) from the lap time.
    """
    t = _clean(tel)
    dist = t["Distance"].to_numpy(dtype=float)
    dist = dist - dist[0]
    length = ref_length or max(step, round(dist[-1] / step) * step)
    return _resample(t, dist * (length / dist[-1]), length, step)


def sector_anchors(ref: pd.DataFrame, ref_sectors, user_sectors) -> list[tuple[float, float]]:
    """(time on the user lap, distance on the reference grid) at the official sector lines.

    `*_sectors` are each lap's official sector-1 and sector-2 times. The reference lap's own
    clock places each line on its distance grid; the user lap crosses it at its own sector time.
    Empty when any time is missing (no anchors: plain stretching)."""
    vals = [float(x) for x in (*ref_sectors, *user_sectors)]
    if len(vals) != 4 or not all(np.isfinite(v) and v > 0 for v in vals):
        return []
    rt, ut = ref["Time"].to_numpy(dtype=float), ref["Distance"].to_numpy(dtype=float)
    return [(vals[2], float(np.interp(vals[0], rt, ut))),
            (vals[2] + vals[3], float(np.interp(vals[0] + vals[1], rt, ut)))]


def lap_anchors(ref: pd.DataFrame, ref_lap: pd.Series, user_lap: pd.Series) -> list[tuple[float, float]]:
    """Sector-line anchors for two laps from the session's lap table (see sector_anchors)."""
    def sectors(lap: pd.Series) -> list[float]:
        return [lap.get("Sector1_s", np.nan), lap.get("Sector2_s", np.nan)]
    return sector_anchors(ref, sectors(ref_lap), sectors(user_lap))


def align_lap(tel: pd.DataFrame, ref: pd.DataFrame, anchors: list[tuple[float, float]] | None = None,
              step: float = GRID_STEP_M) -> pd.DataFrame:
    """Resample a lap onto the reference lap's grid for a point-by-point comparison.

    The lap is stretched to start and end on the reference's line. Distance integrated from
    speed drifts differently on each lap (racing line, wheel-speed error), so stretching alone
    leaves the same corner metres apart mid-lap. `anchors` (see sector_anchors) also pin the
    official sector lines, stretching each sector separately: official timing is the most
    precise position information available. (Matching by X/Y position was tried and scored
    worse against official sector times: the position feed's errors exceed the drift.)
    Implausible anchors (a sector stretched by over 2% more than the whole lap) are ignored."""
    length = float(ref["Distance"].iloc[-1])
    if not anchors:
        return prepare_lap(tel, ref_length=length, step=step)
    t = _clean(tel)
    raw = t["Distance"].to_numpy(dtype=float)
    raw = raw - raw[0]
    times = t["Time"].to_numpy(dtype=float)
    ux = np.array([0.0] + [float(np.interp(tu, times, raw)) for tu, _ in anchors] + [raw[-1]])
    rx = np.array([0.0] + [d for _, d in anchors] + [length])
    du, dr = np.diff(ux), np.diff(rx)
    if np.any(du <= 0) or np.any(dr <= 0) or np.any(np.abs((dr / du) / (length / raw[-1]) - 1) > 0.02):
        return prepare_lap(tel, ref_length=length, step=step)
    return _resample(t, np.interp(raw, ux, rx), length, step)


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


def find_apex(lap: pd.DataFrame, group: dict, bounds: tuple[float, float]) -> tuple[float, bool]:
    """Where the corner's slowest point is on this lap, and whether it is a real dip in speed.

    Corner markers can sit tens of metres from where the car is slowest, especially where one
    corner flows into the next. A real apex is a local minimum of speed at least 3 km/h deep
    within 150 m of the marker(s); the slowest one wins in a complex. Corners without one (taken
    flat, or still accelerating out of the previous corner) have no true minimum speed: the UI
    flags them and words their tips as "speed through the corner"."""
    s0, s1 = bounds
    seg = lap[(lap["Distance"] >= s0) & (lap["Distance"] <= s1)]
    d, v = seg["Distance"].to_numpy(), seg["Speed"].to_numpy()
    idx, _ = find_peaks(-v, prominence=APEX_PROMINENCE_KMH)
    idx = idx[(d[idx] >= group["start"] - APEX_SEARCH_M) & (d[idx] <= group["end"] + APEX_SEARCH_M)]
    if len(idx):
        return float(d[idx[np.argmin(v[idx])]]), True
    return float(group["start"]), False


def annotate_apexes(groups: list[dict], ref: pd.DataFrame, bounds: list[tuple[float, float]]) -> list[dict]:
    """Fix each corner's apex on the reference lap, so both laps are measured at the same place."""
    for g, b in zip(groups, bounds):
        g["apex"], g["has_apex"] = find_apex(ref, g, b)
    return groups


# --------------------------------------------------------------------------- features
def _first(dist: np.ndarray, mask: np.ndarray, default: float) -> float:
    idx = np.flatnonzero(mask)
    return float(dist[idx[0]]) if len(idx) else default


def _brake_onset(d: np.ndarray, v: np.ndarray, frac: np.ndarray, i: int) -> float:
    """Where braking starts, to better than the ~20 m between telemetry samples.

    The brake flag is on/off at ~3.7 Hz, so it only says braking began somewhere between the last
    sample without brake and the first with it. Speed is sampled at the same instants. Under
    roughly constant deceleration, speed squared falls in a straight line with distance
    (v^2 = v0^2 - 2 a x), so the line through v^2 before that gap and the line through v^2 after
    it cross where the car started to slow. (Lines through v itself bend, and put the onset
    up to ~7 m late.)"""
    a = i
    while a > 0 and frac[a] > 0:
        a -= 1
    b = i
    while b < len(d) - 1 and frac[b] < 1:
        b += 1
    da, db = d[a], d[b]
    if db - da <= GRID_STEP_M:
        return float(d[i])
    pre = (d >= da - 30) & (d <= da)
    post = (d >= db) & (d <= db + 20)
    if pre.sum() < 2 or post.sum() < 2:
        return float((da + db) / 2)
    e = (v / 3.6) ** 2                                # m^2/s^2
    m1, c1 = np.polyfit(d[pre], e[pre], 1)
    m2, c2 = np.polyfit(d[post], e[post], 1)
    if m1 - m2 < 5.0:                                 # no clear change of slope: < ~0.25 g
        return float((da + db) / 2)
    return float(np.clip((c2 - c1) / (m1 - m2), da, db))


def segment_features(lap: pd.DataFrame, group: dict, bounds: tuple[float, float]) -> dict:
    s0, s1 = bounds
    seg = lap[(lap["Distance"] >= s0) & (lap["Distance"] <= s1)]
    d = seg["Distance"].to_numpy()
    v = seg["Speed"].to_numpy()
    thr = seg["Throttle"].to_numpy()
    brk = seg["Brake"].to_numpy()
    frac = seg["BrakeFrac"].to_numpy() if "BrakeFrac" in seg else brk.astype(float)
    marker = group["start"]

    # Minimum speed is searched around the corner itself, not along the whole segment. (Measuring
    # at the real apex when there is one, and at the marker otherwise, was tried: it cut the
    # corner model's MAE but lowered its R^2, so it is used only to flag such corners: has_apex.)
    apex_zone = (d >= group["start"] - MARKER_ZONE_M) & (d <= group["end"] + MARKER_ZONE_M)
    if not apex_zone.any():
        apex_zone = np.ones_like(d, dtype=bool)
    i_min = int(np.flatnonzero(apex_zone)[np.argmin(v[apex_zone])])
    d_min = d[i_min]
    has_apex = group["has_apex"] if "has_apex" in group else find_apex(lap, group, bounds)[1]

    before = d <= d_min
    entry_speed = float(v[before].max())
    # Braking point = start of the last braking run before the apex, refined between samples.
    brake_idx = np.flatnonzero(brk & before)
    if len(brake_idx):
        run_start = brake_idx[-1]
        while run_start > 0 and (brk[run_start - 1] or (run_start > 1 and brk[run_start - 2])):
            run_start -= 1
        brake_point = marker - _brake_onset(d, v, frac, run_start)
    else:
        brake_point = 0.0  # no braking at all (flat or lift only)

    after = d >= d_min
    throttle_on = _first(d, after & (thr >= THROTTLE_ON_PCT), s1) - marker
    full_throttle = _first(d, after & (thr >= FULL_THROTTLE_PCT), s1) - marker
    coast = float(((thr < COAST_THROTTLE_PCT) & ~brk).sum() * GRID_STEP_M)
    zone = (d >= group["start"] - MARKER_ZONE_M) & (d <= group["end"] + MARKER_ZONE_M)
    min_throttle = float(thr[zone].min()) if zone.any() else float(thr.min())

    t = lap["Time"].to_numpy()
    dist_all = lap["Distance"].to_numpy()
    seg_time = float(np.interp(s1, dist_all, t) - np.interp(s0, dist_all, t))
    return {
        "corner": group["label"], "start": s0, "end": s1, "marker": marker,
        "seg_time": seg_time, "seg_length": s1 - s0,
        "brake_point": brake_point, "entry_speed": entry_speed, "min_speed": float(v[i_min]),
        "throttle_on": throttle_on, "full_throttle": full_throttle, "coast": coast,
        "exit_speed": float(v[-1]),
        # Display only (not model inputs): where the minimum was, whether the corner has a real
        # slow point (else "minimum speed" is just the lowest reading near the marker), and
        # whether it was taken flat out (no braking, throttle never below full in the corner).
        "apex": float(d_min), "has_apex": bool(has_apex), "min_throttle": min_throttle,
        "flat": bool(brake_point == 0.0 and min_throttle >= FULL_THROTTLE_PCT),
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
    if "has_apex" in ref_tbl:
        out["ref_has_apex"] = ref_tbl["has_apex"].to_numpy()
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
    """Corner-delta rows for the quickest laps of every driver vs the session's fastest lap.
    Telemetry is fetched once per driver for the whole session (bulk) and sliced per lap: half
    the API calls of fetching each lap, and the same samples."""
    from app.data import loader

    valid = loader.valid_laps(session)
    # Reference: the fastest lap whose telemetry is sound (see loader.telemetry_mismatch).
    for _, fastest in valid.nsmallest(5, "LapTime_s").iterrows():
        ref_tel = loader.lap_telemetry(session, fastest, bulk=True)
        if loader.telemetry_ok(ref_tel):
            break
    else:
        return pd.DataFrame()
    ref_lap = prepare_lap(ref_tel)
    ref_len = float(ref_lap["Distance"].iloc[-1])
    groups = group_corners(loader.circuit_corners(session, ref_lap))
    bounds = segment_bounds(groups, ref_len)
    annotate_apexes(groups, ref_lap, bounds)
    ref_tbl = lap_corner_table(ref_lap, groups, bounds)

    quick = valid[valid["LapTime_s"] <= 1.07 * fastest["LapTime_s"]]  # push laps only
    order = quick.groupby("Driver")["LapTime_s"].min().sort_values().index[:max_drivers]
    rows = []
    for drv in order:
        for _, lap in quick[quick["Driver"] == drv].nsmallest(laps_per_driver, "LapTime_s").iterrows():
            try:
                tel = loader.lap_telemetry(session, lap, bulk=True)
                if not loader.telemetry_ok(tel):
                    continue
                user = align_lap(tel, ref_lap, lap_anchors(ref_lap, fastest, lap))
                tbl = corner_deltas(lap_corner_table(user, groups, bounds), ref_tbl)
            except Exception:
                continue
            rows.append(tbl.assign(Driver=drv, LapNumber=int(lap["LapNumber"]), LapTime_s=float(lap["LapTime_s"])))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
