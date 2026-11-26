import subprocess
import sys
from pathlib import Path

import numpy as np

from app.ml import corners as C
from app.ml import ers as E
from app.ml.corner_model import corner_recommendations
from tests.conftest import synthetic_lap


def test_segmentation_covers_lap(lap, corners_df):
    grid = C.prepare_lap(lap)
    groups = C.group_corners(corners_df)
    bounds = C.segment_bounds(groups, float(grid["Distance"].iloc[-1]))
    assert len(bounds) == 3
    assert bounds[0][0] == 0 and np.isclose(bounds[-1][1], grid["Distance"].iloc[-1])
    assert all(a[1] == b[0] for a, b in zip(bounds[:-1], bounds[1:]))


def test_close_corners_are_merged():
    import pandas as pd
    df = pd.DataFrame({"Number": [1, 2, 3], "Letter": "", "Distance": [500.0, 560.0, 1500.0], "X": 0, "Y": 0})
    groups = C.group_corners(df)
    assert [g["label"] for g in groups] == ["T1-T2", "T3"]


def test_features_detect_earlier_braking_and_lower_apex(corners_df):
    ref = C.prepare_lap(synthetic_lap())
    length = float(ref["Distance"].iloc[-1])
    user = C.prepare_lap(synthetic_lap(brake_shift=30, apex_penalty=8, seed=1), ref_length=length)
    groups = C.group_corners(corners_df)
    bounds = C.segment_bounds(groups, length)
    d = C.corner_deltas(C.lap_corner_table(user, groups, bounds), C.lap_corner_table(ref, groups, bounds))
    assert (d["d_brake_point"] > 20).all()            # braked ~30 m earlier
    assert (d["d_min_speed"] < -5).all()              # ~8 km/h slower at the apex
    assert (d[C.TARGET] > 0).all()                    # and it cost time in every corner
    recs = corner_recommendations(d, None)
    assert recs and any("brake" in c["tip"] for c in recs[0]["causes"])


def test_delta_trace_ends_at_lap_time_difference():
    ref = C.prepare_lap(synthetic_lap())
    user = C.prepare_lap(synthetic_lap(apex_penalty=10, seed=2), ref_length=float(ref["Distance"].iloc[-1]))
    delta = C.delta_trace(user, ref)
    assert delta[-1] > 0 and np.isclose(delta[-1], user["Time"].iloc[-1] - ref["Time"].iloc[-1], atol=1e-6)


def test_resampled_lap_keeps_the_full_lap_time():
    """Regression: the grid used to stop at the last whole 5 m, cutting up to ~0.07 s off the
    reference lap, which inflated every gap and the last corner's time loss."""
    ref_tel = synthetic_lap()
    ref_tel["Distance"] *= 1.0007                     # 4002.8 m: not a whole number of grid steps
    ref = C.prepare_lap(ref_tel)
    assert np.isclose(ref["Time"].iloc[-1], ref_tel["Time"].iloc[-1], rtol=0, atol=1e-6)
    user_tel = synthetic_lap(apex_penalty=5, seed=3)
    user = C.prepare_lap(user_tel, ref_length=float(ref["Distance"].iloc[-1]))
    true_gap = user_tel["Time"].iloc[-1] - ref_tel["Time"].iloc[-1]
    assert np.isclose(C.delta_trace(user, ref)[-1], true_gap, rtol=0, atol=1e-6)


def test_energy_value_highest_at_slow_exits(lap):
    bins = E.build_bins(C.prepare_lap(lap))
    g = E.energy_value(bins, E.PRESETS["2026"])
    full = bins["mode"] == "full"
    assert (g[~full] == 0).all() and (g[full] > 0).all()
    # Within the first full-throttle run after T1, value decreases along the straight.
    run = np.flatnonzero(full & (bins["start"] > 800) & (bins["start"] < 1800))
    assert g[run[0]] > g[run[-1]]


def test_ers_respects_limits():
    grid = C.prepare_lap(synthetic_lap())
    for preset in ("2022-2025", "2026"):
        r = E.PRESETS[preset]
        for mode in ("race", "quali"):
            out = E.optimise_lap(grid, r, mode)
            soc = np.array([p["soc_mj"] for p in out["trace"]])
            t = out["totals"]
            assert soc.min() >= -1e-3 and soc.max() <= r.soc_window_mj + 1e-3
            assert t["harvested_braking_mj"] + t["harvested_clipping_mj"] <= r.harvest_limit_mj + 1e-3
            if r.deploy_limit_mj:
                assert t["deployed_mj"] <= r.deploy_limit_mj + 1e-3
            if mode == "race":
                assert t["soc_end_mj"] >= t["soc_start_mj"] - 1e-3   # energy neutral
            assert t["time_gain_s"] >= t["naive_gain_s"] - 1e-6     # optimum beats naive
            assert out["recommendations"]


ERS_THREAD_CHURN = """
import threading
from tests.conftest import synthetic_lap
from app.ml import corners as C, ers as E
{patch}
grid = C.prepare_lap(synthetic_lap())
gains = []
for _ in range(20):   # each solve requested from a fresh thread that then exits, like a server pool
    t = threading.Thread(target=lambda: gains.append(E.optimise_lap(grid, E.PRESETS["2026"], "race")))
    t.start()
    t.join()
assert len(gains) == 20, len(gains)
print("ok")
"""


def test_ers_survives_worker_thread_churn():
    """Regression: SciPy's HiGHS crashed the whole process (Windows access violation) once a thread
    that had run a solve exited. Runs in a subprocess so a crash fails this test, not the test run."""
    r = subprocess.run([sys.executable, "-c", ERS_THREAD_CHURN.format(patch="")],
                       cwd=Path(__file__).resolve().parent.parent, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "ok" in r.stdout, f"exit code {r.returncode}\n{r.stderr[-3000:]}"


def test_2026_taper_limits_high_speed_deploy():
    grid = C.prepare_lap(synthetic_lap())
    out = E.optimise_lap(grid, E.PRESETS["2026"], "quali")
    for p in out["trace"]:
        if p["speed_kmh"] >= 355:
            assert p["deploy_kw"] < 1
