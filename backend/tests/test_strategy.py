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


def test_best_plan_of_every_stop_count_is_listed():
    """Regression: re-orderings of the fastest plan used to fill the whole top-k, hiding the other
    stop counts and with them the 'alternative' advice (6 of 26 real circuits)."""
    cm, _ = toy_cm()
    res = S.enumerate_strategies(cm, pit_loss=20)
    assert {r["stops"] for r in res} == {1, 2, 3} and len(res) <= 30
    times = [r["total_time_loss"] for r in res]
    assert times == sorted(times) and res[0]["gap_to_best"] == 0
    text = S.recommendation_text(res, S.pit_windows(res[0], cm, 20), None)
    alt = [t for t in text if "alternative" in t]
    assert alt and "safety car" in alt[0]          # alternative has more stops than the 1-stop best
    cheap = S.enumerate_strategies(cm, pit_loss=2)  # cheap stops: the best plan stops more often
    assert cheap[0]["stops"] > min(r["stops"] for r in cheap)
    text = S.recommendation_text(cheap, S.pit_windows(cheap[0], cm, 2), None)
    assert "track position" in text[-1]             # alternative with fewer stops: different reason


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


def toy_cm_with_deficits(total=50, cap=45, undercut=0.0):
    curves = {"SOFT": 0.0 + 0.10 * np.arange(1, total + 1), "MEDIUM": 0.3 + 0.06 * np.arange(1, total + 1),
              "HARD": 0.6 + 0.03 * np.arange(1, total + 1)}
    starts = np.arange(1, total + 1)
    grids = {c: np.tile(v[None, :], (total, 1)) for c, v in curves.items()}
    tables = {c: S.cost_table(g, total, starts, cap) for c, g in grids.items()}
    deficits = {c: S.deficit_table(g, total, starts, cap) for c, g in grids.items()}
    return S.CostModel(tables, total, deficits=deficits, undercut=undercut)


def test_tyre_deficit_ignores_fuel_burn():
    """Regression: the undercut compares your worn tyre with a NEW one on the same lap. The
    deficit must be the tyre-age effect only, not mixed with the fuel burnt during the stint."""
    total = 50
    starts = np.arange(1, total + 1)
    age = np.arange(1, total + 1)
    grid = np.array([0.1 * age - 0.05 * (s + age - 1) for s in starts])   # tyre wear minus fuel burn
    D = S.deficit_table(grid, total, starts, cap=45)
    assert np.isclose(D[10, 20], 0.1 * 19) and np.isclose(D[30, 5], 0.1 * 4)


def test_undercut_pressure_brings_stops_forward():
    """Teams stop earlier than the tyre-optimal lap to avoid being undercut. With undercut
    pressure on, the same plan's stop must come earlier, never later."""
    plain = S.enumerate_strategies(toy_cm_with_deficits(), pit_loss=20, max_stops=1)[0]
    pressed = S.enumerate_strategies(toy_cm_with_deficits(undercut=3.0), pit_loss=20, max_stops=1)
    same = next(r for r in pressed if r["sequence"] == plain["sequence"])
    assert same["pit_laps"][0] < plain["pit_laps"][0]


def test_safety_car_simulation_rewards_flexibility():
    cm = toy_cm_with_deficits()
    plans = S.distinct_plans(S.enumerate_strategies(cm, pit_loss=20))
    quiet = S.SafetyCarModel(lap1=0, per_lap=0, vsc_share=0.4, durations={"SC": [4], "VSC": [2]}, cheap={"SC": 0.6, "VSC": 0.7})
    sim = S.simulate_safety_cars(cm, plans, 20, quiet, n_races=200)
    for p in sim["plans"]:   # no safety cars: every race is the plan as computed
        base = next(s for s in plans if s["sequence"] == p["sequence"])["total_time_loss"]
        assert abs(p["expected_loss"] - base) < 0.01 and p["p10"] == p["p90"]
    busy = S.SafetyCarModel(lap1=0.3, per_lap=0.05, vsc_share=0.4, durations={"SC": [4], "VSC": [2]}, cheap={"SC": 0.6, "VSC": 0.7})
    sim2 = S.simulate_safety_cars(cm, plans, 20, busy, n_races=500)
    assert abs(sum(p["win_rate"] for p in sim2["plans"]) - 1) < 1e-9
    for p in sim2["plans"]:  # reacting to a safety car can only save time
        assert p["expected_loss"] <= next(q for q in sim["plans"] if q["sequence"] == p["sequence"])["expected_loss"] + 1e-9
    assert any(p["p10"] < p["p90"] for p in sim2["plans"] if p["stops"])


def test_box_now_under_a_safety_car():
    """Mid-stint, the plan says extend; once a safety car makes this lap's stop cheap, box now."""
    cm = toy_cm_with_deficits()
    curve = 0.0 + 0.10 * np.arange(1, 51)
    row = np.concatenate([[0.0], np.cumsum(curve[10:40])])          # soft with 10 laps on it, 30 left
    cur = S.CurrentState(laps_completed=20, compound="SOFT", tyre_age=10, used_compounds=("SOFT",))
    normal = S.enumerate_strategies(S.CostModel(cm.tables, 50, row), 20, current=cur)[0]
    assert normal["stints"][0]["laps"] > 0                           # not boxing this lap
    sc_row = row.copy()
    sc_row[0] = -(20 - 12)                                            # stop now costs 12 s, not 20 s
    sc = S.enumerate_strategies(S.CostModel(cm.tables, 50, sc_row), 20, current=cur)
    assert sc[0]["stints"][0]["laps"] == 0
    assert "BOX THIS LAP" in S.recommendation_text(sc, S.pit_windows(sc[0], S.CostModel(cm.tables, 50, sc_row), 20, current=cur), cur)[0]


def synthetic_table(n=3000, seed=1):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"Compound": rng.choice(["SOFT", "MEDIUM", "HARD"], n), "TyreLife": rng.integers(1, 40, n),
                       "Circuit": rng.choice(["A", "B"], n), "Season": 2025, "TrackTemp": rng.uniform(20, 50, n),
                       "AirTemp": 25.0, "FreshTyre": 1, "RaceId": rng.choice(list("abcdef"), n),
                       "GapAhead": rng.uniform(0, 3, n), "RaceProgress": rng.uniform(0, 1, n),
                       "Driver": rng.choice(["X", "Y"], n), "Stint": 1})
    rate = df["Compound"].map({"SOFT": 0.1, "MEDIUM": 0.06, "HARD": 0.03})
    offset = df["Compound"].map({"SOFT": -0.2, "MEDIUM": -0.1, "HARD": 0.0})   # new softs are quicker
    dirty_air = 0.4 * np.clip(1.5 - df["GapAhead"], 0, None)
    df["Delta"] = offset + rate * df["TyreLife"] + dirty_air + rng.normal(0, 0.4, n)  # noisy on purpose
    df["LapNumber"] = rng.integers(2, 60, n)
    df["LapTime_s"] = 90 + df["Delta"] - 0.05 * df["LapNumber"]                     # + fuel burn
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
    off = T.compound_offsets(df)                               # recovers the planted compound offsets
    assert abs(off["SOFT"] + 0.2) < 0.1 and abs(off["MEDIUM"] + 0.1) < 0.1 and off["HARD"] == 0
    with_off = T.TyreModel(T.fit_lgbm(df, cats, off), cats, offsets=off)
    assert np.all(np.diff(with_off.curve("A", "SOFT", 2025, 35, 25, 39)) >= -1e-9)   # still monotone
