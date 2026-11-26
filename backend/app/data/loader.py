"""F1 data access built on OpenF1 (see openf1.py for why not FastF1).

A `Session` exposes:
  laps        one row per lap: driver, lap time, stint, compound, tyre life, pit in/out,
              track status (SC/VSC/red flag), deleted flag, weather at the time of the lap
  lap telemetry  distance-indexed speed/throttle/brake/gear/X/Y for any lap

Telemetry arrives at ~3.7 Hz as a time series. Distance is integrated from speed, the same
approach FastF1 uses.
"""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from functools import cached_property, lru_cache

import numpy as np
import pandas as pd

from app.data import openf1

SESSION_CODES = {
    "Practice 1": "FP1", "Practice 2": "FP2", "Practice 3": "FP3", "Sprint Qualifying": "SQ",
    "Sprint Shootout": "SQ", "Sprint": "S", "Qualifying": "Q", "Race": "R",
}
TELEMETRY_COLS = ["Distance", "Time", "Speed", "Throttle", "Brake", "nGear", "RPM", "DRS", "X", "Y"]
DELETED_RE = re.compile(r"CAR (\d+) \([A-Z]+\) (?:LAP )?TIME [\d:.]+ DELETED.*?\bLAP (\d+)\b")
# One lock per session: a session is downloaded once even if several requests ask for it at the
# same time, while requests for other (already loaded) sessions are not held up behind it.
_load_locks: dict[tuple[int, int, str], threading.Lock] = {}
_load_locks_guard = threading.Lock()


# --------------------------------------------------------------------------- calendar
@lru_cache(maxsize=8)
def _meetings(year: int) -> pd.DataFrame:
    meetings = pd.DataFrame(openf1.get("meetings", {"year": year}))
    sessions = pd.DataFrame(openf1.get("sessions", {"year": year}))
    if meetings.empty or sessions.empty:
        raise ValueError(f"No OpenF1 calendar for {year}")
    meetings = meetings[~meetings["meeting_name"].str.contains("Testing", case=False)]
    sessions["date_end"] = pd.to_datetime(sessions["date_end"], utc=True)
    if "is_cancelled" in sessions:
        sessions = sessions[~sessions["is_cancelled"].eq(True)]
    # Cancelled/postponed meetings have no sessions; dropping them keeps official round numbers.
    meetings = meetings[meetings["meeting_key"].isin(sessions["meeting_key"])]
    meetings = meetings.sort_values("date_start").reset_index(drop=True)
    meetings["round"] = np.arange(1, len(meetings) + 1)
    race_end = sessions[sessions["session_name"] == "Race"].groupby("meeting_key")["date_end"].max()
    meetings["race_end"] = meetings["meeting_key"].map(race_end)
    meetings["sessions"] = meetings["meeting_key"].map(
        {k: g.sort_values("date_start").to_dict("records") for k, g in sessions.groupby("meeting_key")})
    return meetings


def get_events(year: int) -> pd.DataFrame:
    m = _meetings(year)
    now = pd.Timestamp.now(tz="UTC")
    return pd.DataFrame({
        "RoundNumber": m["round"], "EventName": m["meeting_name"], "Country": m["country_name"],
        "Location": m["circuit_short_name"], "EventDate": pd.to_datetime(m["date_start"], utc=True),
        "Completed": m["race_end"].notna() & (m["race_end"] < now - pd.Timedelta(hours=3)),
    })


def _meeting(year: int, round_number: int) -> pd.Series:
    m = _meetings(year)
    row = m[m["round"] == round_number]
    if row.empty:
        raise ValueError(f"{year} has no round {round_number}")
    return row.iloc[0]


def get_event_sessions(year: int, round_number: int) -> list[dict]:
    return [{"code": SESSION_CODES.get(s["session_name"], s["session_name"]), "name": s["session_name"],
             "date_utc": s["date_start"], "session_key": int(s["session_key"])}
            for s in _meeting(year, round_number)["sessions"] or []]


# --------------------------------------------------------------------------- session
@dataclass
class Session:
    year: int
    round: int
    code: str
    session_key: int
    meeting: dict
    _tel_cache: dict = field(default_factory=dict, repr=False)

    @property
    def event(self) -> dict:
        return {"EventName": self.meeting["meeting_name"], "Location": self.meeting["circuit_short_name"],
                "Country": self.meeting["country_name"]}

    @property
    def circuit_key(self) -> int:
        return int(self.meeting["circuit_key"])

    @cached_property
    def drivers(self) -> pd.DataFrame:
        d = pd.DataFrame(openf1.get("drivers", {"session_key": self.session_key}))
        if d.empty:
            return pd.DataFrame(columns=["driver_number", "Driver", "Team"])
        d = d.drop_duplicates("driver_number")
        return d.rename(columns={"name_acronym": "Driver", "team_name": "Team"})[["driver_number", "Driver", "Team"]]

    @cached_property
    def results(self) -> pd.DataFrame:
        return pd.DataFrame(openf1.get("session_result", {"session_key": self.session_key}))

    @cached_property
    def race_control(self) -> pd.DataFrame:
        rc = pd.DataFrame(openf1.get("race_control", {"session_key": self.session_key}))
        if not rc.empty:
            rc["date"] = pd.to_datetime(rc["date"], utc=True, format="ISO8601")
        return rc

    @property
    def total_laps(self) -> int:
        r = self.results
        if not r.empty and "number_of_laps" in r:
            return int(pd.to_numeric(r["number_of_laps"], errors="coerce").max())
        return int(self.laps["LapNumber"].max())

    def _neutralised_intervals(self) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
        """Time intervals under safety car ('4'), VSC ('6') or red flag ('5')."""
        rc = self.race_control
        if rc.empty:
            return []
        rc = rc.sort_values("date")
        out, open_ = [], {}
        end_of_session = rc["date"].max() + pd.Timedelta(minutes=5)
        for r in rc.itertuples():
            msg = str(r.message).upper()
            flag = str(getattr(r, "flag", "") or "").upper()
            if "VSC DEPLOYED" in msg or "VIRTUAL SAFETY CAR DEPLOYED" in msg:
                open_.setdefault("6", r.date)
            elif ("VSC ENDING" in msg or "VIRTUAL SAFETY CAR ENDING" in msg) and "6" in open_:
                out.append((open_.pop("6"), r.date + pd.Timedelta(seconds=15), "6"))
            elif "SAFETY CAR DEPLOYED" in msg:
                open_.setdefault("4", r.date)
            elif "SAFETY CAR IN THIS LAP" in msg and "4" in open_:
                out.append((open_.pop("4"), r.date + pd.Timedelta(seconds=120), "4"))
            elif flag == "RED":
                open_.setdefault("5", r.date)
            elif flag == "GREEN" and "5" in open_:
                out.append((open_.pop("5"), r.date, "5"))
        out += [(start, end_of_session, code) for code, start in open_.items()]
        return out

    def _gap_ahead(self, laps: pd.DataFrame) -> np.ndarray:
        """Seconds to the car ahead at the start of each lap (dirty air). Leader / lapped -> NaN."""
        iv = pd.DataFrame(openf1.get("intervals", {"session_key": self.session_key}))
        out = np.full(len(laps), np.nan)
        if iv.empty:
            return out
        iv["date"] = pd.to_datetime(iv["date"], utc=True, format="ISO8601")
        iv["gap"] = pd.to_numeric(iv["interval"], errors="coerce")
        pos = laps.reset_index(drop=True)
        for drv, idx in pos.groupby("DriverNumber").indices.items():
            g = iv[iv["driver_number"] == drv].sort_values("date")
            sub = pos.iloc[idx]
            ok = sub["LapStart"].notna().to_numpy()
            if g.empty or not ok.any():
                continue
            m = pd.merge_asof(sub.loc[ok, ["LapStart"]].reset_index(), g[["date", "gap"]], left_on="LapStart",
                              right_on="date", direction="backward", tolerance=pd.Timedelta(seconds=30))
            out[np.asarray(idx)[ok]] = m.sort_values("index")["gap"].to_numpy()
        return out

    def _deleted(self) -> set[tuple[int, int]]:
        rc = self.race_control
        if rc.empty:
            return set()
        hits = rc["message"].astype(str).str.extract(DELETED_RE).dropna()
        return {(int(a), int(b)) for a, b in hits.itertuples(index=False)}

    @cached_property
    def laps(self) -> pd.DataFrame:
        laps = pd.DataFrame(openf1.get("laps", {"session_key": self.session_key}))
        if laps.empty:
            raise ValueError("No lap data for this session on OpenF1")
        laps = laps.merge(self.drivers, on="driver_number", how="left")
        laps["Driver"] = laps["Driver"].fillna(laps["driver_number"].astype(str))
        laps["LapStart"] = pd.to_datetime(laps["date_start"], utc=True, format="ISO8601")
        laps["LapTime_s"] = pd.to_numeric(laps["lap_duration"], errors="coerce")
        for k in (1, 2):  # official sector times: anchor points for aligning two laps (corners.py)
            col = f"duration_sector_{k}"
            laps[f"Sector{k}_s"] = pd.to_numeric(laps[col], errors="coerce") if col in laps else np.nan
        laps = laps.rename(columns={"driver_number": "DriverNumber", "lap_number": "LapNumber"})
        laps["IsOutLap"] = laps["is_pit_out_lap"].eq(True)

        pits = pd.DataFrame(openf1.get("pit", {"session_key": self.session_key}))
        pit_set = set(zip(pits["driver_number"], pits["lap_number"])) if not pits.empty else set()
        laps["IsInLap"] = [(d, l) in pit_set for d, l in zip(laps["DriverNumber"], laps["LapNumber"])]

        stints = pd.DataFrame(openf1.get("stints", {"session_key": self.session_key}))
        laps["Stint"], laps["Compound"], laps["TyreLife"], laps["FreshTyre"] = np.nan, None, np.nan, None
        for st in stints.itertuples() if not stints.empty else []:
            if pd.isna(st.lap_start) or pd.isna(st.lap_end):
                continue
            m = (laps["DriverNumber"] == st.driver_number) & laps["LapNumber"].between(st.lap_start, st.lap_end)
            age0 = 0 if pd.isna(st.tyre_age_at_start) else int(st.tyre_age_at_start)
            laps.loc[m, "Stint"] = st.stint_number
            laps.loc[m, "Compound"] = str(st.compound).upper() if isinstance(st.compound, str) else None
            laps.loc[m, "TyreLife"] = age0 + laps.loc[m, "LapNumber"] - st.lap_start + 1
            laps.loc[m, "FreshTyre"] = age0 == 0

        intervals = self._neutralised_intervals()
        end = laps["LapStart"] + pd.to_timedelta(laps["LapTime_s"].fillna(120), unit="s")
        status = []
        for s, e in zip(laps["LapStart"], end):
            codes = sorted({c for a, b, c in intervals if pd.notna(s) and s < b and e > a})
            status.append("".join(codes) or "1")
        laps["TrackStatus"] = status
        deleted = self._deleted()
        laps["Deleted"] = [(d, l) in deleted for d, l in zip(laps["DriverNumber"], laps["LapNumber"])]
        laps["IsAccurate"] = laps["LapTime_s"].notna() & laps["LapStart"].notna()

        w = pd.DataFrame(openf1.get("weather", {"session_key": self.session_key}))
        if not w.empty:
            w["date"] = pd.to_datetime(w["date"], utc=True, format="ISO8601")
            w = w.sort_values("date").rename(columns={"air_temperature": "AirTemp", "track_temperature": "TrackTemp"})
            w["Rainfall"] = pd.to_numeric(w["rainfall"], errors="coerce").fillna(0) > 0
            laps = laps.sort_values("LapStart")
            has = laps["LapStart"].notna()
            merged = pd.merge_asof(laps[has], w[["date", "AirTemp", "TrackTemp", "Rainfall"]],
                                   left_on="LapStart", right_on="date", direction="nearest")
            laps = pd.concat([merged.drop(columns="date"), laps[~has]], ignore_index=True)
        for col in ("AirTemp", "TrackTemp", "Rainfall"):
            if col not in laps:
                laps[col] = np.nan
        laps["GapAhead"] = self._gap_ahead(laps) if self.code in ("R", "S") else np.nan
        laps["LapTime"] = pd.to_timedelta(laps["LapTime_s"], unit="s")
        cols = ["Driver", "DriverNumber", "Team", "LapNumber", "LapStart", "LapTime", "LapTime_s", "Sector1_s", "Sector2_s", "Stint",
                "Compound", "TyreLife", "FreshTyre", "IsInLap", "IsOutLap", "TrackStatus", "Deleted",
                "IsAccurate", "AirTemp", "TrackTemp", "Rainfall", "GapAhead"]
        return laps[cols].sort_values(["Driver", "LapNumber"]).reset_index(drop=True)

    # ------------------------------------------------------------------ telemetry
    def _fetch_tel(self, driver_number: int, start: pd.Timestamp | None = None,
                   end: pd.Timestamp | None = None) -> pd.DataFrame:
        params = {"session_key": self.session_key, "driver_number": int(driver_number)}
        filters = None
        if start is not None:
            filters = [f"date>={start.strftime('%Y-%m-%dT%H:%M:%S.%f')}", f"date<={end.strftime('%Y-%m-%dT%H:%M:%S.%f')}"]
        car = pd.DataFrame(openf1.get("car_data", params, filters))
        if car.empty:
            raise ValueError("No car telemetry on OpenF1 for this lap")
        loc = pd.DataFrame(openf1.get("location", params, filters))
        car["date"] = pd.to_datetime(car["date"], utc=True, format="ISO8601")
        car = car.sort_values("date").drop_duplicates("date").reset_index(drop=True)
        if not loc.empty:
            loc["date"] = pd.to_datetime(loc["date"], utc=True, format="ISO8601")
            loc = loc.sort_values("date").drop_duplicates("date")
            car = _attach_position(car, loc)
        return car

    def lap_telemetry(self, lap: pd.Series, bulk: bool = False) -> pd.DataFrame:
        """Telemetry of one lap. bulk=True downloads the driver's whole session once and slices
        it (fewer API calls when processing many laps of the same driver)."""
        t0 = lap["LapStart"]
        dur = float(lap["LapTime_s"])
        t1 = t0 + pd.Timedelta(seconds=dur)
        pad = pd.Timedelta(seconds=2)
        if bulk:
            key = int(lap["DriverNumber"])
            if key not in self._tel_cache:
                self._tel_cache[key] = self._fetch_tel(key)
            raw = self._tel_cache[key]
            raw = raw[(raw["date"] >= t0 - pad) & (raw["date"] <= t1 + pad)]
        else:
            raw = self._fetch_tel(int(lap["DriverNumber"]), t0 - pad, t1 + pad)
        return _slice_lap(raw, t0, dur)


MAX_DISTANCE_MISMATCH = 0.02


def telemetry_mismatch(tel: pd.DataFrame) -> float | None:
    """How far a lap's distance (integrated from speed) is from the length of its X/Y path, as a
    fraction (0.03 = 3% apart). None if the lap has no usable positions.

    OpenF1's car data sometimes has dropouts that make the speed-based distance wrong by several
    percent (in 2026 the Suzuka pole lap came out 6.5% short, which misaligns every lap compared
    with it). The position feed is an independent measure: on sound laps the two agree within
    ~0.7%."""
    if not {"X", "Y"} <= set(tel.columns):
        return None
    xy = tel[["X", "Y"]].to_numpy(dtype=float)
    ok = np.isfinite(xy).all(axis=1)
    if ok.mean() < 0.9:
        return None
    path = float(np.hypot(*np.diff(xy[ok], axis=0).T).sum()) / 10.0   # positions are in decimetres
    if path < 500:
        return None
    return float(tel["Distance"].iloc[-1]) / path - 1.0


def telemetry_ok(tel: pd.DataFrame) -> bool:
    m = telemetry_mismatch(tel)
    return m is None or abs(m) <= MAX_DISTANCE_MISMATCH


def _attach_position(car: pd.DataFrame, loc: pd.DataFrame, max_gap_s: float = 1.0) -> pd.DataFrame:
    """X/Y for every car-data sample, interpolated in time from the position feed.

    The two feeds are sampled separately (~3.6 and ~4.2 Hz). Taking the nearest position sample
    instead puts the car a median ~70 ms (up to ~250 ms) away from where it really was, i.e.
    several metres at racing speed, which shifts corners and the track map. Where the position
    feed has a gap longer than `max_gap_s`, X/Y are left missing rather than invented."""
    tc = car["date"].astype("int64").to_numpy()
    tl = loc["date"].astype("int64").to_numpy()
    if len(tl) < 2:
        return pd.merge_asof(car, loc[["date", "x", "y"]], on="date", direction="nearest",
                             tolerance=pd.Timedelta(seconds=max_gap_s))
    car = car.copy()
    for c in ("x", "y"):
        car[c] = np.interp(tc, tl, pd.to_numeric(loc[c], errors="coerce").to_numpy(dtype=float))
    j = np.clip(np.searchsorted(tl, tc), 1, len(tl) - 1)
    gap = np.minimum(np.abs(tc - tl[j - 1]), np.abs(tl[j] - tc))
    car.loc[gap > max_gap_s * 1e9, ["x", "y"]] = np.nan
    return car


def _slice_lap(raw: pd.DataFrame, t0: pd.Timestamp, duration: float) -> pd.DataFrame:
    """Convert raw samples to lap-relative Time/Distance and cut exactly at lap start/end."""
    if len(raw) < 20:
        raise ValueError("Too few telemetry samples for this lap")
    t = (raw["date"] - t0).dt.total_seconds().to_numpy()
    cols = {"Speed": "speed", "Throttle": "throttle", "Brake": "brake", "nGear": "n_gear",
            "RPM": "rpm", "DRS": "drs", "X": "x", "Y": "y"}
    grid_t = np.concatenate([[0.0], t[(t > 0) & (t < duration)], [duration]])
    out = {"Time": grid_t}
    for k, c in cols.items():
        if c in raw:
            vals = pd.to_numeric(raw[c], errors="coerce").to_numpy(dtype=float)
            ok = ~np.isnan(vals)
            out[k] = np.interp(grid_t, t[ok], vals[ok]) if ok.sum() > 1 else np.full(len(grid_t), np.nan)
    df = pd.DataFrame(out)
    df["Brake"] = df["Brake"] > 0
    v = df["Speed"].to_numpy() / 3.6
    df["Distance"] = np.concatenate([[0.0], np.cumsum(np.diff(grid_t) * (v[1:] + v[:-1]) / 2)])
    return df[[c for c in TELEMETRY_COLS if c in df.columns]]


@lru_cache(maxsize=12)
def _load(year: int, round_number: int, code: str) -> Session:
    meeting = _meeting(year, round_number)
    match = [s for s in meeting["sessions"] or [] if SESSION_CODES.get(s["session_name"], s["session_name"]) == code]
    if not match:
        raise ValueError(f"{meeting['meeting_name']} {year} has no session {code}")
    s = Session(year, round_number, code, int(match[0]["session_key"]), meeting.to_dict())
    _ = s.laps  # fetch eagerly so errors surface here
    return s


def load_session(year: int, round_number: int, session: str, telemetry: bool = True) -> Session:
    """`telemetry` kept for API compatibility: telemetry is fetched lazily per lap."""
    key = (int(year), int(round_number), session.upper())
    with _load_locks_guard:
        lock = _load_locks.setdefault(key, threading.Lock())
    with lock:
        return _load(*key)


def valid_laps(session: Session) -> pd.DataFrame:
    laps = session.laps
    return laps[laps["LapTime_s"].notna() & ~laps["Deleted"] & ~laps["IsInLap"] & ~laps["IsOutLap"]]


def pick_lap(session: Session, driver: str | None = None, lap_number: int | None = None) -> pd.Series:
    """No driver: session's fastest valid lap. No lap number: that driver's fastest valid lap."""
    laps = session.laps
    if driver:
        laps = laps[laps["Driver"] == driver.upper()]
        if laps.empty:
            raise ValueError(f"No laps for driver {driver}")
    if lap_number is None:
        ok = valid_laps(session)
        ok = ok[ok.index.isin(laps.index)]
        if ok.empty:
            raise ValueError("No valid timed lap found")
        return ok.loc[ok["LapTime_s"].idxmin()]
    sel = laps[laps["LapNumber"] == lap_number]
    if sel.empty or pd.isna(sel.iloc[0]["LapTime_s"]):
        raise ValueError(f"Lap {lap_number} of {driver} has no lap time")
    return sel.iloc[0]


def lap_telemetry(session: Session, lap: pd.Series, bulk: bool = False) -> pd.DataFrame:
    return session.lap_telemetry(lap, bulk=bulk)


def lap_label(lap: pd.Series) -> str:
    t = float(lap["LapTime_s"])
    return f"{lap['Driver']} lap {int(lap['LapNumber'])} ({int(t // 60)}:{t % 60:06.3f})"


def circuit_corners(session: Session, ref_lap: pd.DataFrame) -> pd.DataFrame:
    """Corner markers with their distance along `ref_lap` (a lap with X/Y/Distance columns).

    Corner X/Y come from MultiViewer (the source FastF1 uses). Each corner is placed at the
    nearest point of the reference lap's trajectory. If MultiViewer is unavailable, corners are
    detected as clear local minima of the reference lap's speed trace."""
    info = openf1.circuit_info(session.circuit_key, session.year)
    if info and info.get("corners") and "X" in ref_lap and ref_lap["X"].notna().any():
        xy = ref_lap[["X", "Y"]].to_numpy()
        rows = []
        for c in info["corners"]:
            p = np.array([c["trackPosition"]["x"], c["trackPosition"]["y"]])
            i = int(np.argmin(((xy - p) ** 2).sum(axis=1)))
            rows.append({"Number": int(c["number"]), "Letter": c.get("letter") or "",
                         "Distance": float(ref_lap["Distance"].iloc[i]), "X": p[0], "Y": p[1],
                         "Angle": c.get("angle", 0.0)})
        return pd.DataFrame(rows).sort_values("Distance").reset_index(drop=True)
    return _corners_from_speed(ref_lap)


def _corners_from_speed(ref_lap: pd.DataFrame, min_drop_kmh: float = 25.0) -> pd.DataFrame:
    from scipy.signal import find_peaks

    v = ref_lap["Speed"].to_numpy()
    idx, _ = find_peaks(-v, prominence=min_drop_kmh, distance=max(1, int(150 / 5)))
    return pd.DataFrame({"Number": np.arange(1, len(idx) + 1), "Letter": "",
                         "Distance": ref_lap["Distance"].to_numpy()[idx],
                         "X": ref_lap["X"].to_numpy()[idx] if "X" in ref_lap else 0.0,
                         "Y": ref_lap["Y"].to_numpy()[idx] if "Y" in ref_lap else 0.0, "Angle": 0.0})


def session_laps_frame(session: Session, year: int, round_number: int, circuit: str,
                       session_type: str = "R") -> pd.DataFrame:
    """Laps in the 'raw laps' table format used for training (see features.py)."""
    laps = session.laps
    res = session.results
    finish = {}
    if not res.empty and "position" in res:
        nums = session.drivers.set_index("driver_number")["Driver"].to_dict()
        finish = {nums.get(r.driver_number, str(r.driver_number)): r.position for r in res.itertuples()}
    return pd.DataFrame({
        "Season": year, "Round": round_number, "EventName": session.event["EventName"], "Circuit": circuit,
        "SessionType": session_type, "TotalLaps": session.total_laps, "Driver": laps["Driver"],
        "Team": laps["Team"], "LapNumber": laps["LapNumber"], "LapTime_s": laps["LapTime_s"],
        "Stint": laps["Stint"], "Compound": laps["Compound"], "TyreLife": laps["TyreLife"],
        "FreshTyre": laps["FreshTyre"], "IsInLap": laps["IsInLap"], "IsOutLap": laps["IsOutLap"],
        "TrackStatus": laps["TrackStatus"], "IsAccurate": laps["IsAccurate"], "Deleted": laps["Deleted"],
        "Position": laps["Driver"].map(finish), "TrackTemp": laps["TrackTemp"], "AirTemp": laps["AirTemp"],
        "Rainfall": laps["Rainfall"], "GapAhead": laps["GapAhead"],
    })
