import numpy as np
import pandas as pd

from app.ml import strategy as S
from app.ml import tyre_model as T


def toy_cm(total=50, cap=45, current_row=None):
    # Soft: fast but degrades quickly. Hard: slower, degrades slowly.
    life = np.arange(1, total + 1)
    curves = {"SOFT": 0.0 + 0.10 * life, "MEDIUM": 0.3 + 0.06 * life, "HARD": 0.6 + 0.03 * life}
    return S.CostModel(S.tables_from_curves(curves, total, cap), total, current_row), curves


def test_two_compound_rule_enforced():
    cm, _ = toy_cm()
    res = S.enumerate_strategies(cm, pit_loss=20)
    assert res, "expected strategies"
    for r in res:
        assert len(set(r["sequence"])) >= 2
        assert sum(s["laps"] for s in r["stints"]) == 50
        assert r["stints"][-1]["end_lap"] == 50


def test_huge_pit_loss_prefers_fewer_stops():
    cm, _ = toy_cm()
    few = S.enumerate_strategies(cm, pit_loss=60)[0]
    many = S.enumerate_strategies(cm, pit_loss=2)[0]
    assert few["stops"] == 1
    assert many["stops"] >= few["stops"]


def test_one_stop_optimum_matches_brute_force():
    cm, curves = toy_cm()
    pit = 20.0
    best = None
    for a in curves:
        for b in curves:
            if a == b:
                continue
            for l1 in range(3, 48):
                c = curves[a][:l1].sum() + curves[b][:50 - l1].sum() + pit
                if l1 <= 45 and 50 - l1 <= 45 and (best is None or c < best):
                    best = c
    res = S.enumerate_strategies(cm, pit, max_stops=1)
    assert abs(res[0]["total_time_loss"] - best) < 1e-6


def test_start_lap_dependence_is_used():
    # Make laps after lap 25 expensive on SOFT only: the optimiser must keep softs early.
    total = 50
    starts = np.arange(1, total + 1)
    tables = {}
    for comp, base in (("SOFT", 0.0), ("HARD", 0.5)):
        grid = np.empty((total, total))
        for i, s in enumerate(starts):
            laps = s + np.arange(total)
            grid[i] = base + 0.02 * np.arange(1, total + 1) + np.where((comp == "SOFT") & (laps > 25), 2.0, 0.0)
        tables[comp] = S.cost_table(grid, total, starts, 45)
    best = S.enumerate_strategies(S.CostModel(tables, total), pit_loss=20, max_stops=1)[0]
    assert best["sequence"] == ["SOFT", "HARD"] and best["pit_laps"][0] <= 26


def test_stint_cap_respected():
    cm, _ = toy_cm()
    for r in S.enumerate_strategies(cm, pit_loss=20):
        assert all(s["laps"] <= 45 for s in r["stints"])


def test_live_mode_box_or_extend():
    _, curves = toy_cm()
    row = np.concatenate([[0.0], np.cumsum(curves["SOFT"][30:45])])   # soft with 30 laps on it
    row = np.concatenate([row, np.full(21 - len(row), S.INF)])
    cm = S.CostModel(toy_cm()[0].tables, 50, row)
    cur = S.CurrentState(laps_completed=30, compound="SOFT", tyre_age=30, used_compounds=("SOFT",))
    res = S.enumerate_strategies(cm, 20, current=cur)
    best = res[0]
    assert best["stints"][0]["compound"] == "SOFT" and best["stints"][0]["start_lap"] == 31
    assert best["stops"] >= 1                 # must still use a second compound
    w = S.pit_windows(best, cm, 20, current=cur)
    assert w[0]["earliest"] <= w[0]["optimal_lap"] <= w[0]["latest"]
    assert S.recommendation_text(res, w, cur)


def test_tyre_beyond_trusted_range_must_stop():
    row = np.full(11, S.INF)
    row[0] = 0.0                             # only "zero more laps" is allowed
    cm = S.CostModel(toy_cm()[0].tables, 50, row)
    cur = S.CurrentState(laps_completed=40, compound="SOFT", tyre_age=60, used_compounds=("SOFT",))
    res = S.enumerate_strategies(cm, 20, current=cur)
    assert res[0]["stints"][0]["laps"] == 0   # box immediately


def synthetic_table(n=3000, seed=1):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"Compound": rng.choice(["SOFT", "MEDIUM", "HARD"], n), "TyreLife": rng.integers(1, 40, n),
                       "Circuit": rng.choice(["A", "B"], n), "Season": 2025, "TrackTemp": rng.uniform(20, 50, n),
                       "AirTemp": 25.0, "FreshTyre": 1, "RaceId": rng.choice(list("abcdef"), n),
                       "GapAhead": rng.uniform(0, 3, n), "RaceProgress": rng.uniform(0, 1, n),
                       "Driver": rng.choice(["X", "Y"], n), "Stint": 1})
    rate = df["Compound"].map({"SOFT": 0.1, "MEDIUM": 0.06, "HARD": 0.03})
    dirty_air = 0.4 * np.clip(1.5 - df["GapAhead"], 0, None)
    df["Delta"] = rate * df["TyreLife"] + dirty_air + rng.normal(0, 0.4, n)  # noisy on purpose
    return df


def test_lightgbm_curve_is_monotone_and_beats_baseline():
    df = synthetic_table()
    cats = T.categories_of(df)
    model = T.TyreModel(T.fit_lgbm(df, cats), cats)
    curve = model.curve("A", "SOFT", 2025, 35, 25, 39)
    assert np.all(np.diff(curve) >= -1e-9), "older tyre must never be predicted faster"
    assert curve[-1] - curve[0] > 2.0
    for p in (0.1, 0.5, 0.9):   # monotone in tyre age at any fixed race progress
        assert np.all(np.diff(model.curve("B", "HARD", 2025, 30, 25, 39, progress=p)) >= -1e-9)
    # Along a real stint race progress changes too (track rubbering-in), so only shape is fixed.
    grid = model.lap_grid("A", "SOFT", 2025, 35, 25, total_laps=50, starts=np.arange(1, 51), max_age=30)
    assert grid.shape == (50, 30) and np.isfinite(grid).all()
    cv = T.cross_validate(df, n_splits=3)
    assert cv["lightgbm_binned"] < cv["lightgbm"]             # averaging removes lap noise
    assert cv["lightgbm"] < cv["linear_per_compound"]          # learns the dirty-air effect
