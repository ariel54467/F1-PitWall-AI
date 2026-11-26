"""Lap cleaning and feature engineering for the tyre-degradation model.

Input is the "raw laps" table written by scripts/build_dataset.py (one row per lap, every
driver, every race). Output is a modelling table where each row is a clean, representative
green-flag lap with a target that isolates the tyre effect as much as public data allows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.config import DRY_COMPOUNDS, FUEL_EFFECT_S_PER_KG, START_FUEL_KG

# TrackStatus is a string of every status code seen during the lap (FastF1 convention, built in loader.py):
# 1 = green, 2 = yellow, 4 = safety car, 5 = red flag, 6 = VSC, 7 = VSC ending.
GREEN_ONLY = "1"

# RaceProgress (lap / race laps) lets the model absorb what the fixed fuel correction misses
# (real burn rates, track rubbering-in) instead of wrongly blaming it on tyre age.
TYRE_FEATURES = ["Compound", "TyreLife", "Circuit", "Season", "TrackTemp", "AirTemp", "FreshTyre", "GapAhead",
                 "RaceProgress"]
CATEGORICAL = ["Compound", "Circuit"]
TARGET = "Delta"
# Gap to the car ahead is capped: beyond ~3 s the car is effectively in clean air.
# The strategy simulator plans with CLEAN_AIR_GAP, so traffic is not blamed on the tyres.
GAP_CAP_S = 3.0
CLEAN_AIR_GAP = GAP_CAP_S


def race_id(df: pd.DataFrame) -> pd.Series:
    return df["Season"].astype(str) + "-" + df["Round"].astype(int).map("{:02d}".format)


def clean_race_laps(raw: pd.DataFrame, min_laps_per_driver: int = 10) -> pd.DataFrame:
    """Keep laps that reflect normal racing pace on dry tyres.

    Removed: lap 1 (standing start), in/out laps (pit lane), anything not fully green
    (SC/VSC/yellows distort pace), deleted or inaccurate laps, wet compounds, rain,
    and slow outliers (traffic, mistakes) beyond 107% of the driver's median lap.
    """
    df = raw.copy()
    df = df[df["SessionType"] == "R"]
    df = df[df["LapTime_s"].notna() & df["TyreLife"].notna()]
    df = df[df["Compound"].isin(DRY_COMPOUNDS)]
    df = df[df["LapNumber"] > 1]
    df = df[~df["IsInLap"] & ~df["IsOutLap"]]
    df = df[df["TrackStatus"].astype(str) == GREEN_ONLY]
    df = df[~df["Deleted"].eq(True)]
    df = df[df["IsAccurate"].eq(True)]
    df = df[~df["Rainfall"].eq(True)]

    df["RaceId"] = race_id(df)
    med = df.groupby(["RaceId", "Driver"])["LapTime_s"].transform("median")
    df = df[df["LapTime_s"] <= 1.07 * med]

    counts = df.groupby(["RaceId", "Driver"])["LapTime_s"].transform("size")
    return df[counts >= min_laps_per_driver].copy()


def fuel_remaining_kg(lap_number: pd.Series | np.ndarray, total_laps: pd.Series | np.ndarray):
    """Assume START_FUEL_KG at the start, burned evenly over the race distance."""
    frac_done = (np.asarray(lap_number) - 1) / np.asarray(total_laps)
    return START_FUEL_KG * np.clip(1 - frac_done, 0, 1)


def add_fuel_correction(df: pd.DataFrame) -> pd.DataFrame:
    """FuelCorrected = what the lap time would be with an empty tank.

    Without this, a tyre getting older looks *faster* early in a stint because the car is
    getting lighter at the same time. Fuel and tyre age both rise lap by lap, so a model
    can't separate them on its own. We fix the fuel effect from physics/rules of thumb.
    """
    out = df.copy()
    out["FuelKg"] = fuel_remaining_kg(out["LapNumber"], out["TotalLaps"])
    out["FuelCorrected"] = out["LapTime_s"] - FUEL_EFFECT_S_PER_KG * out["FuelKg"]
    return out


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """Delta = fuel-corrected lap time minus that driver's reference pace in that race.

    Using each driver's own reference (5th percentile of their clean laps) removes car and
    driver speed, so what is left is mostly compound + tyre age + conditions.
    """
    out = df.copy()
    ref = out.groupby(["RaceId", "Driver"])["FuelCorrected"].transform(lambda s: s.quantile(0.05))
    out[TARGET] = out["FuelCorrected"] - ref
    return out


def build_tyre_table(raw: pd.DataFrame) -> pd.DataFrame:
    df = clean_race_laps(raw)
    df = add_fuel_correction(df)
    df = add_target(df)
    df["FreshTyre"] = df["FreshTyre"].fillna(True).astype(int)
    gap = df["GapAhead"] if "GapAhead" in df else pd.Series(np.nan, index=df.index)
    df["GapAhead"] = gap.fillna(GAP_CAP_S).clip(0, GAP_CAP_S)   # leader / unknown -> clean air
    df["RaceProgress"] = (df["LapNumber"] / df["TotalLaps"]).clip(0, 1)
    keep = ["RaceId", "Season", "Round", "Circuit", "Driver", "LapNumber", "TotalLaps", "Stint",
            "Compound", "TyreLife", "FreshTyre", "TrackTemp", "AirTemp", "GapAhead", "RaceProgress",
            "LapTime_s", "FuelCorrected", TARGET]
    return df[keep].reset_index(drop=True)


def pit_loss_by_circuit(raw: pd.DataFrame) -> pd.DataFrame:
    """Time lost to a pit stop = (in-lap + out-lap) - 2 x the driver's median green lap.

    Measured from data rather than assumed: it differs a lot between tracks
    (pit lane length and speed limit).
    """
    df = raw[(raw["SessionType"] == "R") & raw["LapTime_s"].notna()].copy()
    df["RaceId"] = race_id(df)
    # Wet races distort it (slow laps on inters, weather-driven stops), so measure in the dry only.
    wet_races = df.loc[df["Rainfall"].eq(True) | ~df["Compound"].isin(DRY_COMPOUNDS), "RaceId"]
    wet_share = wet_races.value_counts() / df["RaceId"].value_counts()
    df = df[~df["RaceId"].isin(wet_share[wet_share > 0.05].index)]
    green = df[(df["TrackStatus"].astype(str) == GREEN_ONLY) & ~df["IsInLap"] & ~df["IsOutLap"]]
    med = green.groupby(["RaceId", "Driver"])["LapTime_s"].median().rename("Median")

    inl = df[df["IsInLap"] & (df["TrackStatus"].astype(str) == GREEN_ONLY)]
    outl = df[df["IsOutLap"] & (df["LapNumber"] > 1) & (df["TrackStatus"].astype(str) == GREEN_ONLY)]
    inl = inl.assign(NextLap=inl["LapNumber"] + 1)[["RaceId", "Circuit", "Driver", "NextLap", "LapTime_s"]]
    outl = outl[["RaceId", "Driver", "LapNumber", "LapTime_s"]].rename(columns={"LapNumber": "NextLap"})
    stops = inl.merge(outl, on=["RaceId", "Driver", "NextLap"], suffixes=("_in", "_out"))
    stops = stops.join(med, on=["RaceId", "Driver"])
    stops["PitLoss"] = stops["LapTime_s_in"] + stops["LapTime_s_out"] - 2 * stops["Median"]
    stops = stops[(stops["PitLoss"] > 10) & (stops["PitLoss"] < 45)]  # drop slow stops / penalties
    return (stops.groupby("Circuit")["PitLoss"].median().round(1).rename("PitLoss").reset_index())


MAX_NEUTRAL_LAPS = 10


def lap_status(raw_race: pd.DataFrame) -> pd.Series:
    """Race-wide state of every lap: 'SC', 'VSC', 'RED' or None (green), from all drivers' TrackStatus."""
    codes = raw_race.groupby("LapNumber")["TrackStatus"].agg(lambda s: set("".join(map(str, s))))

    def kind(c: set) -> str | None:
        return "SC" if "4" in c else "RED" if "5" in c else "VSC" if c & {"6", "7"} else None
    return codes.map(kind)


def neutralisations(raw_race: pd.DataFrame) -> list[dict]:
    """Safety-car / VSC / red-flag periods of one race: start lap, length in laps, type."""
    st = lap_status(raw_race)
    out, cur = [], None
    for lap, kind in st.items():
        if kind and (cur is None or kind != cur["type"] or lap != cur["start"] + cur["laps"]):
            cur = {"start": int(lap), "laps": 1, "type": kind}
            out.append(cur)
        elif kind:
            cur["laps"] += 1
        else:
            cur = None
    return out


def safety_car_stats(raw: pd.DataFrame, prior_races: float = 2.0) -> dict:
    """How often each circuit is neutralised, for the race simulation in strategy.py.

    Two rates per circuit: the chance that something happens on lap 1 (start crashes are far
    more common than anywhere else) and the chance per lap after that. Circuits have only 3-4
    races each, so each rate is shrunk towards the all-circuit rate as if `prior_races` average
    races had been added. Durations and the SC/VSC mix are pooled over all circuits."""
    races = raw[raw["SessionType"] == "R"]
    rows = []
    for (season, rnd), race in races.groupby(["Season", "Round"]):
        ev = neutralisations(race)
        rows.append({"Circuit": race["Circuit"].iloc[0], "laps": int(race["TotalLaps"].max()),
                     "lap1": any(e["start"] == 1 for e in ev),
                     "later": sum(e["start"] > 1 for e in ev), "any": bool(ev), "events": ev})
    df = pd.DataFrame(rows)
    if df.empty:
        return {}
    g_lap1 = df["lap1"].mean()
    g_rate = df["later"].sum() / (df["laps"] - 1).sum()
    g_any = df["any"].mean()
    avg_laps = df["laps"].mean()
    circuits = {}
    for circ, d in df.groupby("Circuit"):
        k = prior_races
        circuits[circ] = {
            "races": int(len(d)),
            "lap1": round(float((d["lap1"].sum() + k * g_lap1) / (len(d) + k)), 4),
            "per_lap": round(float((d["later"].sum() + k * g_rate * (avg_laps - 1)) / ((d["laps"] - 1).sum() + k * (avg_laps - 1))), 5),
            "any": round(float((d["any"].sum() + k * g_any) / (len(d) + k)), 3),
        }
    # Red flags count as safety cars (the race is neutralised and a stop is cheap). Lengths are
    # capped: a period the race-control feed never closed would otherwise last to the flag.
    events = [e for evs in df["events"] for e in evs]
    sc = [min(e["laps"], MAX_NEUTRAL_LAPS) for e in events if e["type"] == "SC"]
    vsc = [min(e["laps"], MAX_NEUTRAL_LAPS) for e in events if e["type"] == "VSC"]
    return {"circuits": circuits,
            "pooled": {"lap1": round(float(g_lap1), 4), "per_lap": round(float(g_rate), 5), "any": round(float(g_any), 3)},
            "vsc_share": round(len(vsc) / max(1, len(events)), 3),
            "durations": {"SC": sc or [4], "VSC": vsc or [2]}}


CHEAP_STOP_LAPS = 2   # a stop is only cheap in the first laps of a SC/VSC, before the field bunches up


def pit_loss_neutralised(raw: pd.DataFrame, green: dict[str, float]) -> dict[str, float]:
    """Pit loss for a stop in the first CHEAP_STOP_LAPS laps of a safety car / VSC, as a
    fraction of the green-flag pit loss at the same track.

    A stop costs the time spent in the pit lane relative to cars that stay out. Under a safety
    car everyone is slow, so that difference shrinks, but only at first: once the field has
    bunched up behind the safety car, a stop costs almost as much as under green (measured:
    ~0.6 of the green loss in the first two laps, ~0.9 after). Each stop is compared with the
    median of the drivers who did not stop over the same two laps (in-lap + out-lap); the result
    is divided by the same measurement for clean green-flag stops, so method bias cancels."""
    ratios: dict[str, list[float]] = {"GREEN": [], "SC": [], "VSC": []}
    races = raw[(raw["SessionType"] == "R") & raw["LapTime_s"].notna()]
    for _, race in races.groupby(["Season", "Round"]):
        circ = race["Circuit"].iloc[0]
        if circ not in green:
            continue
        st = lap_status(race)
        events = [e for e in neutralisations(race) if e["type"] in ("SC", "VSC")]
        t = race.pivot_table(index="Driver", columns="LapNumber", values="LapTime_s", aggfunc="first")
        stopped = race[race["IsInLap"]].groupby("LapNumber")["Driver"].apply(set)
        for lap, drivers in stopped.items():
            if lap not in t.columns or lap + 1 not in t.columns:
                continue
            early = next((e["type"] for e in events if e["start"] <= lap < e["start"] + CHEAP_STOP_LAPS), None)
            if early:
                kind = early
            elif not any(st.get(x) for x in (lap - 1, lap, lap + 1, lap + 2)):
                kind = "GREEN"
            else:
                continue          # later in a neutralisation, or right next to one: not clean
            pair = t[lap] + t[lap + 1]
            others = pair[~pair.index.isin(drivers)].dropna()
            if len(others) < 5:
                continue
            base = float(others.median())
            for drv in drivers:
                if drv in pair.index and pd.notna(pair[drv]):
                    r = (float(pair[drv]) - base) / green[circ]
                    if 0 < r < 1.5:
                        ratios[kind].append(r)
    if len(ratios["GREEN"]) < 50:
        return {}
    g = float(np.median(ratios["GREEN"]))
    return {k: round(float(np.median(v)) / g, 3) for k, v in ratios.items() if k != "GREEN" and len(v) >= 10}


def race_summary(raw: pd.DataFrame) -> pd.DataFrame:
    """Typical race length and conditions per circuit (used to prefill the strategy form)."""
    df = raw[raw["SessionType"] == "R"]
    g = df.groupby(["Circuit", "Season"]).agg(TotalLaps=("TotalLaps", "max"),
                                              TrackTemp=("TrackTemp", "median"),
                                              AirTemp=("AirTemp", "median")).reset_index()
    return g.sort_values("Season").groupby("Circuit").tail(1).reset_index(drop=True)


def actual_strategies(raw_race: pd.DataFrame) -> list[dict]:
    """What each driver actually did in a race: list of stints with compound and laps."""
    out = []
    df = raw_race.sort_values(["Driver", "LapNumber"])
    for drv, laps in df.groupby("Driver"):
        stints = []
        for _, st in laps.groupby("Stint"):
            stints.append({"compound": str(st["Compound"].iloc[0]),
                           "start_lap": int(st["LapNumber"].min()),
                           "end_lap": int(st["LapNumber"].max())})
        pos = laps["Position"].dropna()
        out.append({"driver": drv, "team": str(laps["Team"].iloc[0]),
                    "finish_position": int(pos.iloc[-1]) if len(pos) else None,
                    "stints": stints})
    return sorted(out, key=lambda d: d["finish_position"] or 99)
