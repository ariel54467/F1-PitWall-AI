"""Download F1 data from OpenF1 and save it as parquet files for training.

Two datasets:
  laps     one row per lap for every race (tyre degradation + pit loss). ~8 API calls per race.
  corners  one row per (lap, corner) from qualifying telemetry (driving-coach model). Heavier.

Resumable: finished sessions are skipped, so you can stop it and re-run. Every API response is
cached on disk, so re-runs are fast. OpenF1 has data from 2023 onwards.

    python -m scripts.build_dataset laps --years 2023 2024 2025 2026
    python -m scripts.build_dataset corners --years 2026 2025
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import DATA_DIR, RAW_LAPS_DIR  # noqa: E402
from app.data import loader  # noqa: E402
from app.ml import corners as corner_mod  # noqa: E402

CORNERS_DIR = DATA_DIR / "raw" / "corners"
CORNERS_DIR.mkdir(parents=True, exist_ok=True)


def completed_events(year: int) -> pd.DataFrame:
    ev = loader.get_events(year)
    return ev[ev["Completed"]]


def build_laps(years: list[int]) -> None:
    for year in years:
        for ev in completed_events(year).itertuples():
            out = RAW_LAPS_DIR / f"{year}_{ev.RoundNumber:02d}_R.parquet"
            if out.exists():
                continue
            t = time.time()
            try:
                s = loader.load_session(year, ev.RoundNumber, "R")
                df = loader.session_laps_frame(s, year, ev.RoundNumber, ev.Location, "R")
            except Exception as exc:
                print(f"[laps] {year} R{ev.RoundNumber:02d} {ev.EventName}: skipped ({exc})", flush=True)
                continue
            df.to_parquet(out, index=False)
            print(f"[laps] {year} R{ev.RoundNumber:02d} {ev.EventName}: {len(df)} laps ({time.time() - t:.0f}s)", flush=True)


def build_corners(years: list[int], laps_per_driver: int, max_drivers: int) -> None:
    for year in years:
        for ev in completed_events(year).itertuples():
            out = CORNERS_DIR / f"{year}_{ev.RoundNumber:02d}_Q.parquet"
            if out.exists():
                continue
            t = time.time()
            try:
                s = loader.load_session(year, ev.RoundNumber, "Q")
                rows = corner_mod.session_corner_rows(s, laps_per_driver, max_drivers)
            except Exception as exc:
                print(f"[corners] {year} R{ev.RoundNumber:02d} {ev.EventName}: skipped ({exc})", flush=True)
                continue
            if rows.empty:
                print(f"[corners] {year} R{ev.RoundNumber:02d}: no rows", flush=True)
                continue
            rows.assign(Season=year, Round=ev.RoundNumber, Circuit=ev.Location).to_parquet(out, index=False)
            print(f"[corners] {year} R{ev.RoundNumber:02d} {ev.EventName}: {len(rows)} rows ({time.time() - t:.0f}s)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["laps", "corners"])
    p.add_argument("--years", type=int, nargs="+", default=[2023, 2024, 2025, 2026])
    p.add_argument("--laps-per-driver", type=int, default=2)
    p.add_argument("--max-drivers", type=int, default=10)
    a = p.parse_args()
    if a.dataset == "laps":
        build_laps(a.years)
    else:
        build_corners(a.years, a.laps_per_driver, a.max_drivers)


if __name__ == "__main__":
    main()
