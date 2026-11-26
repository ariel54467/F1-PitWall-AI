"""Parse and validate user-uploaded CSV files.

Two formats:
  telemetry  one lap, distance-indexed: Distance [m], Speed [km/h], Throttle [0-100], Brake [0/1]
             optional: Time [s], nGear, X, Y
  stints     one row per lap: Lap, Compound, TyreLife, LapTime ([s] or m:ss.sss), optional Stint and
             Green (1 = green-flag lap, 0 = safety car / VSC / yellow; non-green laps are ignored)

Validation is forgiving where intent is obvious (Throttle in 0-1 is rescaled, Brake given as
pressure % becomes on/off, Time is integrated from speed if missing) and strict where it isn't.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from app.config import DRY_COMPOUNDS

TELEMETRY_REQUIRED = ["Distance", "Speed", "Throttle", "Brake"]
TELEMETRY_OPTIONAL = ["Time", "nGear", "X", "Y"]
STINTS_REQUIRED = ["Lap", "Compound", "TyreLife", "LapTime"]


class UploadError(ValueError):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def _read(raw: bytes) -> pd.DataFrame:
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise UploadError([f"Could not read CSV: {exc}"]) from exc
    # Case-insensitive column matching so 'speed' or 'SPEED' also work.
    return df


def _match_columns(df: pd.DataFrame, wanted: list[str]) -> pd.DataFrame:
    lower = {c.lower().strip(): c for c in df.columns}
    rename = {lower[w.lower()]: w for w in wanted if w.lower() in lower}
    return df.rename(columns=rename)


def parse_telemetry(raw: bytes) -> tuple[pd.DataFrame, list[str]]:
    df = _match_columns(_read(raw), TELEMETRY_REQUIRED + TELEMETRY_OPTIONAL)
    errors, warnings = [], []
    missing = [c for c in TELEMETRY_REQUIRED if c not in df.columns]
    if missing:
        raise UploadError([f"Missing required column(s): {', '.join(missing)}"])
    for c in TELEMETRY_REQUIRED + [c for c in TELEMETRY_OPTIONAL if c in df.columns]:
        if c == "Brake" and df[c].dtype == object:
            df[c] = df[c].astype(str).str.lower().isin(["true", "1", "yes"])
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=TELEMETRY_REQUIRED)
    if len(df) < 100:
        errors.append(f"Need at least 100 telemetry rows for one lap, got {len(df)}.")
    if errors:
        raise UploadError(errors)

    df = df.sort_values("Distance").drop_duplicates("Distance").reset_index(drop=True)
    if df["Distance"].iloc[-1] - df["Distance"].iloc[0] < 1000:
        raise UploadError(["Distance covers less than 1 km: is this a full lap in metres?"])
    if df["Speed"].max() < 120:
        warnings.append("Max speed is under 120. Speed should be in km/h; m/s values look like this.")
    if df["Throttle"].max() <= 1.0:
        df["Throttle"] = df["Throttle"] * 100
        warnings.append("Throttle looked like 0-1; rescaled to 0-100.")
    if df["Brake"].max() > 1.0:
        df["Brake"] = df["Brake"] > 10  # pressure % -> on/off
        warnings.append("Brake looked like a pressure %; treated as on above 10%.")
    df["Brake"] = df["Brake"].astype(bool)
    if "Time" not in df.columns or df["Time"].isna().any():
        v = df["Speed"].clip(lower=10) / 3.6
        ds = df["Distance"].diff().fillna(0)
        df["Time"] = (ds / v).cumsum()
        warnings.append("No Time column: lap time integrated from speed and distance.")
    df["Time"] = df["Time"] - df["Time"].iloc[0]
    return df, warnings


def _lap_time_seconds(s: pd.Series) -> pd.Series:
    def conv(v):
        if pd.isna(v):
            return np.nan
        if isinstance(v, (int, float, np.number)):
            return float(v)
        v = str(v).strip()
        if ":" in v:
            m, sec = v.rsplit(":", 1)
            return int(m) * 60 + float(sec)
        return float(v)
    return s.map(conv)


def parse_stints(raw: bytes) -> tuple[pd.DataFrame, list[str]]:
    df = _match_columns(_read(raw), STINTS_REQUIRED + ["Stint", "Green"])
    warnings: list[str] = []
    missing = [c for c in STINTS_REQUIRED if c not in df.columns]
    if missing:
        raise UploadError([f"Missing required column(s): {', '.join(missing)}"])
    try:
        df["LapTime"] = _lap_time_seconds(df["LapTime"])
    except ValueError as exc:
        raise UploadError([f"LapTime must be seconds or m:ss.sss ({exc})"]) from exc
    df["Compound"] = df["Compound"].astype(str).str.upper().str.strip()
    df["Lap"] = pd.to_numeric(df["Lap"], errors="coerce")
    df["TyreLife"] = pd.to_numeric(df["TyreLife"], errors="coerce")
    df = df.dropna(subset=STINTS_REQUIRED)
    bad = sorted(set(df["Compound"]) - set(DRY_COMPOUNDS))
    if bad:
        warnings.append(f"Ignoring non-dry or unknown compounds: {', '.join(bad)}")
        df = df[df["Compound"].isin(DRY_COMPOUNDS)]
    if len(df) < 5:
        raise UploadError(["Need at least 5 dry laps."])
    if "Stint" not in df.columns:
        # New stint whenever compound changes or tyre life resets.
        new = (df["Compound"] != df["Compound"].shift()) | (df["TyreLife"] < df["TyreLife"].shift())
        df["Stint"] = new.cumsum()
        warnings.append("No Stint column: stints inferred from compound changes / tyre-life resets.")
    return df.sort_values("Lap").reset_index(drop=True), warnings


TELEMETRY_TEMPLATE = "Distance,Time,Speed,Throttle,Brake,nGear,X,Y\n0,0.000,295,100,0,8,0,0\n5,0.061,295,100,0,8,4.9,0.3\n"
STINTS_TEMPLATE = "Lap,Stint,Compound,TyreLife,LapTime,Green\n2,1,MEDIUM,2,1:36.512,1\n3,1,MEDIUM,3,96.401,1\n"
