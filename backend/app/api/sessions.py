"""Session picker endpoints: year -> event -> session -> driver -> lap, plus CSV export."""
from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, HTTPException
from fastapi.responses import PlainTextResponse

from app.data import loader
from app.data.openf1 import OpenF1Error
from app.services import OPENF1_BUSY, lap_or_404, session_or_404, telemetry_or_404

router = APIRouter(prefix="/sessions", tags=["sessions"])


@router.get("/events")
def events(year: int):
    try:
        df = loader.get_events(year)
    except OpenF1Error as exc:
        raise HTTPException(503, OPENF1_BUSY) from exc
    except Exception as exc:
        raise HTTPException(404, f"No calendar for {year}: {exc}") from exc
    return [{"round": int(r.RoundNumber), "name": r.EventName, "country": r.Country,
             "location": r.Location, "date": str(r.EventDate.date()), "completed": bool(r.Completed)}
            for r in df.itertuples()]


@router.get("/{year}/{rnd}")
def event_sessions(year: int, rnd: int):
    try:
        return loader.get_event_sessions(year, rnd)
    except OpenF1Error as exc:
        raise HTTPException(503, OPENF1_BUSY) from exc
    except ValueError as exc:  # no such round
        raise HTTPException(404, str(exc)) from exc


@router.get("/{year}/{rnd}/{session}/drivers")
def drivers(year: int, rnd: int, session: str):
    s = session_or_404(year, rnd, session)
    valid = loader.valid_laps(s)
    out = []
    for drv, laps in s.laps.groupby("Driver"):
        best = valid.loc[valid["Driver"] == drv, "LapTime_s"].min()
        team = laps["Team"].dropna()
        out.append({"driver": drv, "team": team.iloc[0] if len(team) else "",
                    "best_lap_s": None if pd.isna(best) else round(float(best), 3), "laps": int(len(laps))})
    return sorted(out, key=lambda d: d["best_lap_s"] or 1e9)


@router.get("/{year}/{rnd}/{session}/laps")
def laps(year: int, rnd: int, session: str, driver: str):
    s = session_or_404(year, rnd, session)
    df = s.laps[s.laps["Driver"] == driver.upper()]
    if df.empty:
        raise HTTPException(404, f"No laps for {driver}")
    valid = loader.valid_laps(s)
    fastest = valid.loc[valid["Driver"] == driver.upper(), "LapTime_s"].min()
    return [{"lap": int(r.LapNumber), "time_s": None if pd.isna(r.LapTime_s) else round(float(r.LapTime_s), 3),
             "compound": r.Compound if isinstance(r.Compound, str) else None,
             "tyre_life": None if pd.isna(r.TyreLife) else int(r.TyreLife),
             "pit": bool(r.IsInLap or r.IsOutLap), "deleted": bool(r.Deleted),
             "status": r.TrackStatus, "fastest": bool(pd.notna(r.LapTime_s) and r.LapTime_s == fastest)}
            for r in df.itertuples()]


@router.get("/{year}/{rnd}/{session}/telemetry.csv", response_class=PlainTextResponse)
def telemetry_csv(year: int, rnd: int, session: str, driver: str | None = None, lap: int | None = None):
    """Export one lap in the upload format, so users can see (and reuse) the CSV schema."""
    s = session_or_404(year, rnd, session)
    the_lap = lap_or_404(s, driver, lap)
    tel = telemetry_or_404(s, the_lap)
    tel["Brake"] = tel["Brake"].astype(int)
    name = f"{year}_R{rnd:02d}_{session}_{the_lap['Driver']}_lap{int(the_lap['LapNumber'])}.csv"
    return PlainTextResponse(tel.round(3).to_csv(index=False), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="{name}"'})
