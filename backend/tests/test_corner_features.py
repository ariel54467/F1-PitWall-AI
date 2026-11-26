"""Corner measurements on laps sampled the way OpenF1 samples them (~3.6 Hz)."""
import numpy as np
import pandas as pd

from app.ml import corners as C


def sampled_lap(brake_at=1000.0, phase=0.0, hz=3.6, v_top=300.0, v_apex=100.0, decel=45.0, accel=12.0):
    """A straight-brake-accelerate lap simulated at 1 ms, then sampled every 1/hz s from `phase`.
    Returns (telemetry, apex distance)."""
    dt, v, x, t = 0.001, v_top / 3.6, 0.0, 0.0
    rows, phase_ = [], "approach"
    hold_until = None
    while x < 3000:
        if phase_ == "approach" and x >= brake_at:
            phase_ = "brake"
        if phase_ == "brake" and v <= v_apex / 3.6:
            phase_, hold_until = "apex", x + 50
        if phase_ == "apex" and x >= hold_until:
            phase_ = "exit"
        a = {"approach": 0.0, "brake": -decel, "apex": 0.0, "exit": accel}[phase_]
        rows.append((t, x, v * 3.6, phase_ == "brake"))
        v = min(max(v + a * dt, v_apex / 3.6), v_top / 3.6)
        x += v * dt
        t += dt
    truth = pd.DataFrame(rows, columns=["Time", "Distance", "Speed", "Brake"])
    apex_d = float(truth.loc[truth["Speed"].idxmin(), "Distance"])
    # Like loader._slice_lap: samples every 1/hz s, plus the exact start and end of the lap.
    end = truth["Time"].iloc[-1]
    ts = np.unique(np.concatenate([[0.0], np.arange(phase, end, 1 / hz), [end]]))
    idx = np.minimum(np.searchsorted(truth["Time"].to_numpy(), ts), len(truth) - 1)
    s = truth.iloc[idx].reset_index(drop=True)
    s["Throttle"] = np.where(s["Brake"], 0.0, 100.0)
    return s, apex_d


def test_braking_point_is_found_between_samples():
    """The brake flag alone only brackets the onset within ~23 m at 300 km/h; the speed trace
    pins it down. Truth: braking starts 1000 m in, i.e. this far before the corner marker."""
    new_err, flag_err = [], []
    for phase in np.linspace(0, 1 / 3.6, 12, endpoint=False):
        tel, apex_d = sampled_lap(phase=phase)
        lap = C.prepare_lap(tel)
        group = {"start": apex_d, "end": apex_d, "label": "T1"}
        f = C.segment_features(lap, group, (0.0, float(lap["Distance"].iloc[-1])))
        truth = apex_d - 1000.0
        new_err.append(abs(f["brake_point"] - truth))
        off = tel[~tel["Brake"] & (tel["Distance"] < 1000)]["Distance"].iloc[-1]
        on = tel[tel["Brake"]]["Distance"].iloc[0]
        flag_err.append(abs((apex_d - (off + on) / 2) - truth))   # midpoint of the flag's gap
    assert np.mean(new_err) < 2.0, new_err
    assert np.mean(new_err) < 0.3 * np.mean(flag_err), (np.mean(new_err), np.mean(flag_err))


def test_real_apex_is_found_even_when_the_marker_is_off():
    """Markers can sit tens of metres from the slowest point; find_apex still finds the dip."""
    tel, apex_d = sampled_lap()
    lap = C.prepare_lap(tel)
    group = {"start": apex_d + 90, "end": apex_d + 90, "label": "T1"}   # marker 90 m past the apex
    where, real = C.find_apex(lap, group, (0.0, float(lap["Distance"].iloc[-1])))
    assert real and abs(where - apex_d) < 40


def test_corner_without_a_dip_is_flagged():
    """A corner on the acceleration out of another one has no slowest point of its own; it is
    flagged so the UI doesn't present its 'minimum speed' as an apex."""
    tel, apex_d = sampled_lap()
    lap = C.prepare_lap(tel)
    marker = apex_d + 400                       # on the exit, speed still rising
    group = {"start": marker, "end": marker, "label": "T2"}
    f = C.segment_features(lap, group, (apex_d + 200, float(lap["Distance"].iloc[-1])))
    assert not f["has_apex"]


def test_flat_out_corner_is_flagged():
    d = np.arange(0, 2005, 5.0)
    v = 290 + 10 * np.cos(d / 2000 * 2 * np.pi)   # gentle speed change, never off throttle
    tel = pd.DataFrame({"Distance": d, "Speed": v, "Throttle": 100.0, "Brake": False,
                        "Time": np.concatenate([[0], np.cumsum(np.diff(d) / (v[1:] / 3.6))])})
    lap = C.prepare_lap(tel)
    f = C.segment_features(lap, {"start": 1000.0, "end": 1000.0, "label": "T9"}, (0.0, 2000.0))
    assert f["flat"] and f["brake_point"] == 0.0


def test_broken_telemetry_is_detected():
    """Speed dropouts in OpenF1's car data can make a lap's integrated distance wrong by several
    percent (a 2026 pole lap came out 6.5% short); its X/Y path gives it away."""
    from app.data import loader
    from tests.conftest import synthetic_lap
    lap = synthetic_lap()
    radius_dm = 4000 / (2 * np.pi) * 10                     # positions are in decimetres
    ang = lap["Distance"] / 4000 * 2 * np.pi
    lap["X"], lap["Y"] = radius_dm * np.cos(ang), radius_dm * np.sin(ang)
    assert abs(loader.telemetry_mismatch(lap)) < 0.01 and loader.telemetry_ok(lap)
    assert not loader.telemetry_ok(lap.assign(Distance=lap["Distance"] * 0.935))
    assert loader.telemetry_mismatch(lap.drop(columns=["X", "Y"])) is None   # nothing to check against


def test_sector_anchors_pin_the_alignment():
    """With official sector times as anchors, the aligned lap reaches each sector line exactly
    at its official sector time, however the lap's own distance drifted."""
    tel, _ = sampled_lap()
    ref = C.prepare_lap(tel)
    drifted = tel.copy()
    drifted["Distance"] = drifted["Distance"] * np.where(drifted["Distance"] < 1500, 1.01, 0.995)
    drifted["Distance"] = drifted["Distance"].cummax()
    s1, s2 = 10.0, 9.0    # official-style sector times (same lap, so same times on both)
    anchors = C.sector_anchors(ref, [s1, s2], [s1, s2])
    aligned = C.align_lap(drifted, ref, anchors)
    for t_line, d_line in anchors:
        assert abs(np.interp(d_line, aligned["Distance"], aligned["Time"]) - t_line) < 0.01
    assert C.sector_anchors(ref, [s1, np.nan], [s1, s2]) == []   # missing time: no anchors
