"""Coaching from your own laps in the game.

Each lap is compared with your best lap of the session, corner by corner, by the same analysis
as the Driving coach (app/api/telemetry.compare_laps: SHAP-explained tips from the corner model).
The game also sends channels real F1 timing doesn't: wheel slip, brake pressure, the surface
under each wheel and tyre/brake temperatures. They add what the time loss alone can't say:
lock-ups, wheelspin, running off track, braking too softly, and tyres or brakes out of their
working range.

Corners are found from the speed trace (every clear slow point), so they are numbered C1, C2...
in lap order, which can differ from a circuit's official turn numbers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.api.telemetry import compare_laps
from app.data import loader
from app.ml import corners as C
from app.ml.corner_model import headline
from scripts.record_game import EXTRA_COLS, WHEELS

BASE_COLS = ["Distance", "Time", "Speed", "Throttle", "Brake", "nGear", "X", "Y"]
LOCK_SLIP = -0.25        # a front wheel slipping this much under braking is locking up
SPIN_SLIP = 0.25         # a rear wheel slipping this much on the throttle is spinning up
OFF_TRACK = {4: "gravel", 5: "mud", 6: "sand", 7: "grass"}   # two or more wheels on these: off track
MIN_RUN = 3              # samples in a row before a lock-up / wheelspin / off counts (~50 ms at 60 Hz)
# Working ranges used for the temperature calls. The game's HUD shows tyre cores as green
# roughly from the low 80s to about 105 C; carbon brakes work from a few hundred to about 1000 C.
TYRE_HOT_C, TYRE_COLD_C = 105, 80
BRAKE_HOT_C, BRAKE_COLD_C = 1000, 300
SOFT_PEAK_PCT = 85       # peak brake pressure below this where the best lap brakes at 95%+: braking too softly


def lap_frame(samples: list) -> pd.DataFrame:
    """A lap's samples (see scripts/record_game.py) as a telemetry DataFrame the coach reads."""
    extra = len(samples) > 0 and len(samples[0]) == len(BASE_COLS) + len(EXTRA_COLS)
    df = pd.DataFrame(samples, columns=BASE_COLS + (EXTRA_COLS if extra else []))
    df["Brake"] = df["Brake"].astype(bool)
    if df["X"].isna().any():
        df = df.drop(columns=["X", "Y"])
    return df


def game_corner_groups(ref_grid: pd.DataFrame) -> list[dict]:
    """Corner complexes on a game lap, from its slow points (labelled C1, C2...)."""
    groups = C.group_corners(loader.corners_from_speed(ref_grid))
    for g in groups:
        g["labels"] = ["C" + label[1:] for label in g["labels"]]
        g["label"] = g["labels"][0] if len(g["labels"]) == 1 else f"{g['labels'][0]}-{g['labels'][-1]}"
    return groups


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) index pairs of runs of True at least MIN_RUN long."""
    out, start = [], None
    for i, v in enumerate(np.append(mask, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= MIN_RUN:
                out.append((start, i - 1))
            start = None
    return out


def _col(df: pd.DataFrame, name: str) -> np.ndarray | None:
    return df[name].to_numpy(dtype=float) if name in df and df[name].notna().any() else None


def lap_events(df: pd.DataFrame) -> list[dict]:
    """Lock-ups, wheelspin and trips off track on one lap, in lap order."""
    d = df["Distance"].to_numpy(dtype=float)
    events = []
    slip = {w: _col(df, f"SlipRatio{w}") for w in WHEELS}
    pressure = _col(df, "BrakePressure")
    if slip["FL"] is not None and slip["FR"] is not None and pressure is not None:
        front = np.minimum(slip["FL"], slip["FR"])
        for a, b in _runs((pressure > 20) & (front < LOCK_SLIP)):
            seg = slice(a, b + 1)
            wheel = "front-left" if np.nanmin(slip["FL"][seg]) < np.nanmin(slip["FR"][seg]) else "front-right"
            events.append({"kind": "lockup", "distance": float(d[a]), "detail": wheel})
    if slip["RL"] is not None and slip["RR"] is not None:
        rear = np.maximum(slip["RL"], slip["RR"])
        thr = df["Throttle"].to_numpy(dtype=float)
        for a, _b in _runs((thr > 20) & (rear > SPIN_SLIP)):
            events.append({"kind": "wheelspin", "distance": float(d[a]), "detail": "rears"})
    surf = [_col(df, f"Surface{w}") for w in WHEELS]
    if all(s is not None for s in surf):
        off = np.sum([np.isin(s, list(OFF_TRACK)) for s in surf], axis=0) >= 2
        for a, b in _runs(off):
            kinds = [OFF_TRACK.get(int(s[i]), "") for s in surf for i in (a, b)]
            events.append({"kind": "off", "distance": float(d[a]), "detail": max(set(kinds) - {""}, key=kinds.count)})
    return sorted(events, key=lambda e: e["distance"])


def thermal_summary(df: pd.DataFrame) -> dict | None:
    """Average tyre core and surface temperatures and the peak brake temperature per wheel."""
    if _col(df, "TyreInnerFL") is None:
        return None
    out = {}
    for name, col, agg in (("tyre_inner", "TyreInner", np.nanmean), ("tyre_surface", "TyreSurface", np.nanmean),
                           ("brake_peak", "BrakeTemp", np.nanmax), ("pressure", "TyrePressure", np.nanmean)):
        vals = {w: _col(df, f"{col}{w}") for w in WHEELS}
        if all(v is not None for v in vals.values()):
            out[name] = {w: round(float(agg(v)), 1) for w, v in vals.items()}
    return out


def brake_peaks(df: pd.DataFrame, corners: list[dict]) -> dict[str, float]:
    """Peak brake pressure (%) in each corner's segment."""
    p = _col(df, "BrakePressure")
    if p is None:
        return {}
    d = df["Distance"].to_numpy(dtype=float)
    out = {}
    for c in corners:
        m = (d >= c["start"]) & (d <= c["end"])
        if m.any():
            out[c["corner"]] = float(np.nanmax(p[m]))
    return out


def _corner_at(corners: list[dict], distance: float) -> str | None:
    return next((c["corner"] for c in corners if c["start"] <= distance <= c["end"]), None)


EVENT_TIPS = {
    "lockup": ("Lock-up (game data)", "you locked the {detail}: ease the first hit of the brake and release it smoothly"),
    "wheelspin": ("Wheelspin (game data)", "the rears spun up on exit: feed the throttle in more progressively"),
    "off": ("Off track (game data)", "you put two wheels in the {detail}: run a tighter line here"),
}


def compare_game_laps(user: list, ref: list, user_label: str, ref_label: str,
                      user_name: str, ref_name: str) -> dict:
    """compare_laps for two game laps, with the game-only findings added: lock-ups, wheelspin and
    offs as extra causes on the corners they happened in, soft braking, and a "game" section."""
    udf, rdf = lap_frame(user), lap_frame(ref)
    out = compare_laps(udf, rdf, game_corner_groups, user=(user_label, user_name), ref=(ref_label, ref_name))
    corners = out["corners"]
    events = lap_events(udf)
    for e in events:
        e["corner"] = _corner_at(corners, e["distance"])
    peaks_u, peaks_r = brake_peaks(udf, corners), brake_peaks(rdf, corners)
    recs = {r["corner"]: r for r in out["recommendations"]}
    for e in events:
        rec = recs.get(e["corner"])
        if rec is not None:
            feature, tip = EVENT_TIPS[e["kind"]]
            if not any(c["feature"] == feature for c in rec["causes"]):
                rec["causes"].append({"feature": feature, "seconds": None, "share": None, "tip": tip.format(**e)})
    for corner, rec in recs.items():
        pu, pr = peaks_u.get(corner), peaks_r.get(corner)
        if pu is not None and pr is not None and pu < SOFT_PEAK_PCT and pr >= 95:
            rec["causes"].append({"feature": "Brake pressure (game data)", "seconds": None, "share": None,
                                  "tip": f"brake harder at the start of the zone: peak {pu:.0f}% vs {pr:.0f}% on {ref_name}"})
    for rec in out["recommendations"]:
        rec["headline"] = headline(rec)   # again: game-data causes were added
    out["game"] = {"events": events, "thermal": thermal_summary(udf), "ref_thermal": thermal_summary(rdf),
                   "brake_peaks": {c: [peaks_u.get(c), peaks_r.get(c)] for c in peaks_r}}
    return out


def thermal_calls(summary: dict | None, ref: dict | None = None) -> list[tuple[str, str, str]]:
    """(code, priority, text) for tyres or brakes outside their working range on a lap."""
    if not summary:
        return []
    calls = []
    inner = summary.get("tyre_inner") or {}
    if inner:
        front, rear = (inner["FL"] + inner["FR"]) / 2, (inner["RL"] + inner["RR"]) / 2
        if rear > TYRE_HOT_C and rear >= front:
            calls.append(("tyres_hot_rear", "advice", f"Rear tyres are overheating ({rear:.0f} C core). Be gentler "
                          "with the throttle out of slow corners and avoid sliding the rear."))
        elif front > TYRE_HOT_C:
            calls.append(("tyres_hot_front", "advice", f"Front tyres are overheating ({front:.0f} C core). Less steering "
                          "lock and a slightly earlier, straighter brake will stop them scrubbing."))
        elif max(front, rear) < TYRE_COLD_C:
            calls.append(("tyres_cold", "advice", f"Tyres are below their window ({min(front, rear):.0f} C core): "
                          "push on the straights and brake a little harder to bring the temperature up."))
        side = (inner["FL"] + inner["RL"]) / 2 - (inner["FR"] + inner["RR"]) / 2
        if abs(side) > 10:
            hot = "left" if side > 0 else "right"
            calls.append(("tyres_side", "info", f"The {hot}-side tyres run {abs(side):.0f} C hotter: this track "
                          f"loads the {hot} side, so they'll wear first."))
    peak = summary.get("brake_peak") or {}
    if peak:
        hottest = max(peak, key=peak.get)
        if peak[hottest] > BRAKE_HOT_C:
            wheel = {"FL": "front-left", "FR": "front-right", "RL": "rear-left", "RR": "rear-right"}[hottest]
            calls.append(("brakes_hot", "advice", f"The {wheel} brake peaked at {peak[hottest]:.0f} C. Lift and "
                          "coast a few metres before the heavy stops to bring it down."))
        elif max(peak.values()) < BRAKE_COLD_C:
            calls.append(("brakes_cold", "info", f"Brakes are cold (peak {max(peak.values()):.0f} C). Keep some "
                          "temperature in them before the next big stop."))
    return calls


def segment_times(samples: list, ref_grid: pd.DataFrame, groups: list[dict],
                  bounds: list[tuple[float, float]]) -> list[float]:
    """Time spent in each corner segment of the reference grid (for the ideal lap)."""
    grid = C.align_lap(lap_frame(samples), ref_grid)
    return C.lap_corner_table(grid, groups, bounds)["seg_time"].tolist()


def reference(samples: list) -> tuple[pd.DataFrame, list[dict], list[tuple[float, float]]]:
    """The best lap's distance grid, corner complexes and segment bounds."""
    grid = C.prepare_lap(lap_frame(samples))
    groups = game_corner_groups(grid)
    bounds = C.segment_bounds(groups, float(grid["Distance"].iloc[-1]))
    C.annotate_apexes(groups, grid, bounds)
    return grid, groups, bounds
