"""The Pacedex importer, fed a database laid out like Pacedex's, finds the in and out laps and writes
CSVs that the upload parsers accept."""
import sqlite3
import sys

import numpy as np

from app.data.uploads import parse_stints, parse_telemetry
from scripts import import_pacedex

TRACK, LAP_S, UID, CAR = 4000, 60.0, "10690790944703275512", 3
# Per lap: Pacedex's stop count, tyre age, the car's compound, and the lap's visual compound.
# Like a real recording: the count is how many stops so far and missed the stop after lap 3,
# and lap 3 (the in-lap) already shows the softs fitted at the end of it. Lap 6 is an in-lap
# for a stop-go that kept the same tyres, which the count did pick up.
LAPS = {1: (0, 0, 17, 17), 2: (0, 1, 17, 17), 3: (0, 2, 17, 16), 4: (0, 0, 16, 16),
        5: (0, 1, 16, 16), 6: (1, 2, 16, 16), 7: (1, 3, 16, 16), 8: (1, 4, 16, 16)}


def pacedex_db(path):
    con = sqlite3.connect(path)
    con.executescript("""
        create table sessions (session_uid text primary key, track_id integer, track_name text,
            session_type integer, track_temp integer, air_temp integer, total_laps integer,
            track_length integer, started_at text);
        create table session_drivers (session_uid text, car_idx integer, is_player integer);
        create table laps (session_uid text, lap_number integer, lap_time_ms integer, is_valid integer,
            visual_compound integer);
        create table car_laps (session_uid text, car_idx integer, lap_number integer, lap_time_ms integer,
            compound integer, tyre_age integer, pit integer);
        create table car_samples (session_uid text, car_idx integer, lap_number integer, lap_distance real,
            t_ms integer, speed integer, throttle real, brake real, gear integer, x real, z real);
    """)
    con.execute("insert into sessions values (?, 42, 'Madring (Madrid, Espanha)', 15, 35, 24, 8, ?, ?)",
                (UID, TRACK, "2026-11-28T20:53:59"))
    con.executemany("insert into session_drivers values (?, ?, ?)", [(UID, CAR, 1), (UID, 0, 0)])
    for n, (stops, age, compound, visual) in LAPS.items():
        ms = int(LAP_S * 1000) + n
        con.execute("insert into laps values (?, ?, ?, 1, ?)", (UID, n, ms, visual))
        con.execute("insert into car_laps values (?, ?, ?, ?, ?, ?, ?)", (UID, CAR, n, ms, compound, age, stops))
        t = np.arange(0, LAP_S, 0.1)
        d, a = TRACK * t / LAP_S, 2 * np.pi * t / LAP_S
        con.executemany("insert into car_samples values (?, ?, ?, ?, ?, 240, 1.0, 0.0, 7, ?, ?)",
                        [(UID, CAR, n, float(di), int(ti * 1000), float(np.cos(ai) * 600), float(np.sin(ai) * 600))
                         for ti, di, ai in zip(t, d, a)])
    con.commit()
    con.close()


def test_pit_laps_reads_the_stop_count_as_a_count():
    car_laps = {n: {"pit": stops, "tyre_age": age} for n, (stops, age, _, _) in LAPS.items()}
    assert import_pacedex.pit_laps(car_laps) == {3, 4, 6, 7}


def test_importer_writes_uploadable_laps_and_stints(tmp_path, monkeypatch):
    db, out = tmp_path / "pacedex.db", tmp_path / "out"
    pacedex_db(db)
    monkeypatch.setattr(sys, "argv", ["import_pacedex", "--db", str(db), "--out", str(out)])
    import_pacedex.main()
    (folder,) = out.iterdir()
    assert folder.name.endswith("_madring_race")

    laps = sorted(folder.glob("lap*.csv"))
    assert [p.name[:5] for p in laps] == ["lap02", "lap05", "lap08"]  # no standing start, in or out laps
    for p in laps:
        df, _ = parse_telemetry(p.read_bytes())
        assert df["Distance"].max() > TRACK - 50

    stints, _ = parse_stints((folder / "stints.csv").read_bytes())
    assert stints["Lap"].tolist() == list(range(1, 9))
    assert stints["Compound"].tolist() == ["MEDIUM"] * 3 + ["SOFT"] * 5
    assert stints["TyreLife"].tolist() == [1, 2, 3, 1, 2, 3, 4, 5]
    assert stints["Stint"].tolist() == [1] * 3 + [2] * 5
    assert stints["Green"].tolist() == [0, 1, 0, 0, 1, 0, 0, 1]
    assert "Circuit: Madring" in (folder / "session.txt").read_text()
