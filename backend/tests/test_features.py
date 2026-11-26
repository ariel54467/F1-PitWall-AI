import numpy as np
import pandas as pd

from app.config import FUEL_EFFECT_S_PER_KG, START_FUEL_KG
from app.data import features


def raw_race(n_laps=30, drivers=("AAA", "BBB")):
    rows = []
    for drv in drivers:
        for lap in range(1, n_laps + 1):
            rows.append({"Season": 2025, "Round": 1, "EventName": "Test GP", "Circuit": "Testville",
                         "SessionType": "R", "TotalLaps": n_laps, "Driver": drv, "Team": "T",
                         "LapNumber": lap, "LapTime_s": 90 + 0.05 * lap, "Stint": 1 if lap <= 15 else 2,
                         "Compound": "MEDIUM" if lap <= 15 else "HARD",
                         "TyreLife": lap if lap <= 15 else lap - 15, "FreshTyre": True,
                         "IsInLap": lap == 15, "IsOutLap": lap == 16, "TrackStatus": "1",
                         "IsAccurate": True, "Deleted": False, "Position": 1 if drv == "AAA" else 2,
                         "TrackTemp": 35.0, "AirTemp": 25.0, "Rainfall": False})
    df = pd.DataFrame(rows)
    df.loc[(df["LapNumber"].between(20, 22)), "TrackStatus"] = "4"   # safety car
    df.loc[(df["Driver"] == "AAA") & (df["LapNumber"] == 10), "LapTime_s"] = 130  # traffic / mistake
    df.loc[(df["Driver"] == "AAA") & (df["LapNumber"] == 15), "LapTime_s"] = 110
    df.loc[(df["Driver"] == "AAA") & (df["LapNumber"] == 16), "LapTime_s"] = 112
    return df


def test_cleaning_drops_non_representative_laps():
    clean = features.clean_race_laps(raw_race())
    assert 1 not in clean["LapNumber"].values                       # standing start
    assert not clean["LapNumber"].isin([15, 16]).any()              # in/out laps
    assert not clean["LapNumber"].isin([20, 21, 22]).any()          # safety car
    assert not ((clean["Driver"] == "AAA") & (clean["LapNumber"] == 10)).any()  # 107% outlier


def test_fuel_correction_removes_fuel_effect():
    df = features.add_fuel_correction(raw_race())
    first, last = df.iloc[0], df[df["Driver"] == "AAA"].iloc[-1]
    assert np.isclose(first["FuelKg"], START_FUEL_KG)
    assert last["FuelKg"] < 5
    assert np.isclose(first["LapTime_s"] - first["FuelCorrected"], FUEL_EFFECT_S_PER_KG * START_FUEL_KG)


def test_target_is_relative_to_driver_reference():
    table = features.build_tyre_table(raw_race())
    for _, g in table.groupby("Driver"):
        assert g["Delta"].quantile(0.05) == np.float64(0) or abs(g["Delta"].quantile(0.05)) < 1e-9


def test_pit_loss_measured():
    raw = raw_race()
    pl = features.pit_loss_by_circuit(raw)
    assert len(pl) == 1 and 15 < pl["PitLoss"].iloc[0] < 50


def test_neutralisations_and_safety_car_stats():
    race = raw_race()
    assert features.neutralisations(race) == [{"start": 20, "laps": 3, "type": "SC"}]
    other = raw_race().assign(Round=2)                      # a second, clean race at the same track
    other["TrackStatus"] = "1"
    stats = features.safety_car_stats(pd.concat([race, other]))
    c = stats["circuits"]["Testville"]
    assert c["races"] == 2 and 0 < c["any"] < 1 and c["lap1"] == 0 and c["per_lap"] > 0
    assert stats["durations"]["SC"] == [3]


def test_actual_strategies():
    strat = features.actual_strategies(raw_race())
    assert strat[0]["driver"] == "AAA" and len(strat[0]["stints"]) == 2
    assert strat[0]["stints"][0]["compound"] == "MEDIUM"
