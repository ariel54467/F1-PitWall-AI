"""Turn sessions recorded by Pacedex, a telemetry app for the F1 25 game, into CSVs this app reads.

Pacedex keeps what it records in a SQLite database. This script reads a copy of it (so Pacedex can
keep running), takes your own car's laps and writes the same files as scripts/record_game.py, one
folder per session:

    python -m scripts.import_pacedex                      # finds Pacedex's database by itself
    python -m scripts.import_pacedex --db path\\to\\pacedex.db --out my_laps

  lap03_1-25.686.csv   one per whole lap: upload it on Driving coach or ERS
  stints.csv           one row per timed lap: upload it on Tyre strategy > Upload your stints
  session.txt          circuit, race length and temperatures to enter next to the stints upload

Lap 1 of a race starts on the grid rather than at the line, so it gets no lap file. Running the
script again rewrites the same folders, so run it after each new session.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
import sys
import tempfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.record_game import (BRAKE_ON, COMPOUNDS, DEFAULT_OUT, TRACKS, fmt_time, save_lap,  # noqa: E402
                                 trim_lap, write_stints)

SESSION_TYPES = {**dict.fromkeys(range(1, 5), "practice"), **dict.fromkeys(range(5, 10), "qualifying"),
                 **dict.fromkeys(range(10, 15), "sprint-shootout"), **dict.fromkeys(range(15, 18), "race"),
                 18: "time-trial"}
# The tables and columns read. Pacedex is a separate app whose database can change between versions.
NEEDED = {
    "sessions": ["session_uid", "track_id", "session_type", "track_temp", "air_temp", "total_laps",
                 "track_length", "started_at"],
    "session_drivers": ["session_uid", "car_idx", "is_player"],
    "laps": ["session_uid", "lap_number", "lap_time_ms", "is_valid", "visual_compound"],
    "car_laps": ["session_uid", "car_idx", "lap_number", "lap_time_ms", "compound", "tyre_age", "pit"],
    "car_samples": ["session_uid", "car_idx", "lap_number", "lap_distance", "t_ms", "speed", "throttle",
                    "brake", "gear", "x", "z"],
}


def find_db() -> Path | None:
    """Pacedex's database. The Microsoft Store install keeps it inside the app's package folder."""
    local, roaming = Path(os.environ.get("LOCALAPPDATA", "")), Path(os.environ.get("APPDATA", ""))
    hits = list((local / "Packages").glob("*Pacedex*/LocalCache/Roaming/pacedex/pacedex.db"))
    hits += [p for p in [roaming / "pacedex" / "pacedex.db"] if p.exists()]
    return max(hits, key=lambda p: p.stat().st_mtime) if hits else None


def open_copy(db: Path, tmp: Path) -> sqlite3.Connection:
    """Pacedex writes through a write-ahead log, so the database is copied with its -wal and -shm files."""
    for suffix in ("", "-wal", "-shm"):
        src = db.with_name(db.name + suffix)
        if src.exists():
            shutil.copy2(src, tmp / src.name)
    con = sqlite3.connect(tmp / db.name)
    con.row_factory = sqlite3.Row
    return con


def columns(con: sqlite3.Connection, table: str) -> set[str]:
    return {r[1] for r in con.execute(f"pragma table_info({table})")}


def player_samples(con, uid: str, car: int) -> dict[int, list]:
    """The player's samples per lap, in the order Pacedex stored them."""
    laps: dict[int, list] = {}
    for r in con.execute("select lap_number, lap_distance, t_ms, speed, throttle, brake, gear, x, z from car_samples "
                         "where session_uid = ? and car_idx = ? order by rowid", (uid, car)):
        if r["lap_distance"] is None or r["t_ms"] is None or r["lap_distance"] < 0:
            continue
        lap, t = laps.setdefault(r["lap_number"], []), r["t_ms"] / 1000
        if lap and t == lap[-1][1]:
            continue
        if lap and t < lap[-1][1]:  # flashback or restart: drop what was driven after that point
            lap[:] = [s for s in lap if s[1] < t]
        lap.append((round(r["lap_distance"], 2), t, r["speed"], round(100 * (r["throttle"] or 0), 1),
                    int((r["brake"] or 0) > BRAKE_ON), r["gear"], r["x"], r["z"]))
    return laps


def pit_laps(car_laps: dict[int, dict]) -> set[int]:
    """In and out laps. Pacedex's `pit` is how many stops the car has made so far, not whether it
    stopped on that lap, and it can lag a stop behind. So a stop is found where that count goes up
    (on the way in: that lap is the in-lap) or where the tyre age stops counting one per lap (a new
    set: that lap and the one before it)."""
    found: set[int] = set()
    stops, last_age = 0, None  # last_age: (lap, tyre age) last seen
    for n in sorted(car_laps):
        cl = car_laps[n]
        if cl.get("pit") is not None:
            if cl["pit"] > stops:
                found |= {n, n + 1}
            stops = max(stops, cl["pit"])
        if cl.get("tyre_age") is not None:
            if last_age is not None:
                lap, age = last_age
                if cl["tyre_age"] < age or cl["tyre_age"] > age + (n - lap):
                    found |= {n - 1, n}
            last_age = (n, cl["tyre_age"])
    return found


def track_name(s: sqlite3.Row) -> str:
    """The game's name for the track, or Pacedex's ("Madring (Madrid, Espanha)" -> "Madring") for
    tracks newer than the list in record_game.py."""
    tid = s["track_id"]
    if tid is not None and 0 <= tid < len(TRACKS):
        return TRACKS[tid]
    own = s["track_name"] if "track_name" in s.keys() else None
    return own.split(" (")[0].strip() if own else f"Track {tid}"


def import_session(con, s: sqlite3.Row, out: Path) -> None:
    uid = s["session_uid"]
    track = track_name(s)
    kind = SESSION_TYPES.get(s["session_type"], f"session-{s['session_type']}")
    started = datetime.fromisoformat(s["started_at"]) if s["started_at"] else datetime.now()
    print(f"\n{track}, {kind}, {started:%Y-%m-%d %H:%M}")

    player = con.execute("select car_idx from session_drivers where session_uid = ? and is_player = 1",
                         (uid,)).fetchone()
    if player is None:
        print("  no player car in this session: skipped")
        return
    car = player[0]
    laps = {r["lap_number"]: dict(r) for r in con.execute(
        "select lap_number, lap_time_ms, is_valid, visual_compound from laps where session_uid = ?", (uid,))}
    car_laps = {r["lap_number"]: dict(r) for r in con.execute(
        "select lap_number, lap_time_ms, compound, tyre_age, pit from car_laps where session_uid = ? and car_idx = ?",
        (uid, car))}
    lap_ms = {n: (laps.get(n, {}).get("lap_time_ms") or car_laps.get(n, {}).get("lap_time_ms"))
              for n in set(laps) | set(car_laps)}
    timed = sorted(n for n, ms in lap_ms.items() if ms)
    if not timed:
        print("  no timed laps: skipped")
        return

    # Laps under a safety car, VSC or formation lap, or with a yellow flag shown to the player.
    flagged: set[int] = set()
    if {"lap_number", "safety_car", "fia_flag"} <= columns(con, "telemetry"):
        flagged |= {r[0] for r in con.execute("select distinct lap_number from telemetry where session_uid = ? "
                                              "and (safety_car > 0 or fia_flag = 3)", (uid,))}
    if {"lap", "sc"} <= columns(con, "session_laps"):
        flagged |= {r[0] for r in con.execute("select lap from session_laps where session_uid = ? and sc != 0", (uid,))}

    folder = out / f"pacedex_{started:%Y-%m-%d_%H%M%S}_{track.lower().replace(' ', '-')}_{kind}"
    folder.mkdir(parents=True, exist_ok=True)
    samples_by_lap = player_samples(con, uid, car)
    length = s["track_length"] or 0
    in_out = pit_laps(car_laps)
    rows, saved = [], 0
    for n in timed:
        lp, cl, lap_time = laps.get(n, {}), car_laps.get(n, {}), lap_ms[n] / 1000
        samples, complete = trim_lap(samples_by_lap.get(n, []), lap_time, length)
        pit = n in in_out
        code = lp.get("visual_compound") or cl.get("compound")
        compound = COMPOUNDS.get(int(code), "UNKNOWN") if code is not None else "UNKNOWN"
        prev = rows[-1] if rows else None
        if cl.get("tyre_age") is not None:
            life = int(cl["tyre_age"]) + 1
        elif prev and prev["Compound"] == compound and prev["TyreLife"] != "" and not pit:
            life = prev["TyreLife"] + 1  # Pacedex sometimes has no tyre age for the last lap
        else:
            life = ""
        if (prev and prev["Compound"] != "UNKNOWN" and life != "" and prev["TyreLife"] != ""
                and life == prev["TyreLife"] + n - prev["Lap"]):
            # Still on the same set. On an in-lap Pacedex can already show the compound fitted at the stop.
            compound = prev["Compound"]
        rows.append({"Lap": n, "Compound": compound, "TyreLife": life, "LapTime": round(lap_time, 3),
                     "Green": int(complete and not (pit or n in flagged or n == 1))})
        if kind == "race" and n == 1:
            print(f"Lap  1  {fmt_time(lap_time)}  standing start: in stints.csv only")
            continue
        saved += save_lap(folder, n, lap_time, lp.get("is_valid") == 0, pit, complete, samples)
    write_stints(folder, rows, {"track": track, **{k: s[k] for k in
                                ("track_length", "total_laps", "track_temp", "air_temp")}})
    print(f"  {len(rows)} timed laps, {saved} lap files, stints.csv -> {folder}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Turn Pacedex sessions into CSVs for PitWall AI.")
    ap.add_argument("--db", type=Path, help="Pacedex's pacedex.db (found by itself if left out)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"folder for the CSVs (default {DEFAULT_OUT})")
    args = ap.parse_args()
    db = args.db or find_db()
    if db is None or not db.exists():
        raise SystemExit("Pacedex's database wasn't found. Pass it with --db (the file is called pacedex.db).")
    print(f"Reading a copy of {db}")
    with tempfile.TemporaryDirectory() as tmp:
        con = open_copy(db, Path(tmp))
        try:
            missing = [f"{t}.{c}" for t, cols in NEEDED.items() for c in cols if c not in columns(con, t)]
            if missing:
                raise SystemExit("This Pacedex version stores its data differently. Missing: " + ", ".join(missing))
            for s in con.execute("select * from sessions order by started_at").fetchall():
                import_session(con, s, args.out)
        finally:
            con.close()


if __name__ == "__main__":
    main()
