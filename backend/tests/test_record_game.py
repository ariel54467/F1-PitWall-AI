"""The game recorder, fed with packets laid out as the F1 23 / F1 24 / F1 25 UDP specifications define
them, writes CSVs that the upload parsers accept."""
import csv
import struct

import numpy as np
import pytest

from app.data.uploads import parse_stints, parse_telemetry
from scripts.record_game import Recorder

TRACK, HZ = 4000, 20
# Full per-car records from the game's UDP specification (the recorder reads only a few fields).
LAP_24 = struct.Struct("<IIHBHBHBHBfffBBBBBBBBBBBBBBBHHBfB")  # 57 bytes, F1 24 and F1 25
LAP_23 = struct.Struct("<IIHBHBHHfffBBBBBBBBBBBBBBBHHB")      # 50 bytes, F1 23
TELEMETRY = struct.Struct("<HfffBbHBBH4H4B4BH4f4B")             # 60 bytes
STATUS = struct.Struct("<BBBBBfffHHBBHBBBbfffBfffB")            # 55 bytes
MOTION = struct.Struct("<ffffffhhhhhhffffff")                   # 60 bytes
SESSION = struct.Struct("<BbbBHBbBHHBBBBBB" + "fb" * 21 + "B")  # up to the safety-car status


def packet(fmt, pid, body):
    return struct.pack("<HBBBBBQfIIBB", fmt, fmt % 100, 1, 0, 1, pid, 7, 0.0, 0, 0, 0, 255) + body


def frame(fmt, lap, cur_ms, last_ms, d, v, thr, brake, pit, age, compound, sc):
    tail = (1, lap, pit, 0, 0, 0, 0, 0, 0, 0, 0, 1, 4, 2, 0, 0, 0, 0)
    rec = (LAP_23.pack(last_ms, cur_ms, *[0] * 6, d, d, 0.0, *tail) if fmt == 2023 else
           LAP_24.pack(last_ms, cur_ms, *[0] * 8, d, d, 0.0, *tail, 0.0, 0))
    a = d / TRACK * 2 * np.pi
    session = SESSION.pack(0, 35, 24, 10, TRACK, 15, 7, 0, 0, 0, 80, 0, 0, 255, 0, 0, *[0.0, 0] * 21, sc)
    return [
        packet(fmt, 1, session.ljust(724, b"\0")),
        packet(fmt, 0, MOTION.pack(np.cos(a) * 600, 1.0, np.sin(a) * 600, *[0.0] * 3, *[0] * 6, *[0.0] * 6) * 22),
        packet(fmt, 2, rec * 22 + bytes(2)),
        packet(fmt, 6, TELEMETRY.pack(int(v), thr, 0.0, brake, 0, 7, 11000, 0, 50, 0, *[500] * 4, *[90] * 4,
                                      *[100] * 4, 110, *[23.0] * 4, *[0] * 4) * 22 + bytes(3)),
        packet(fmt, 7, STATUS.pack(0, 0, 0, 56, 0, 50.0, 110.0, 20.0, 13000, 4000, 8, 0, 0, 18, compound, age, 1,
                                   0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0) * 22),
    ]


def speed_at(d):
    """300 km/h straights, braking over 150 m into 90 km/h corners at 1 km and 3 km."""
    for c in (1000, 3000):
        if c - 150 <= d <= c:
            return 300 - 210 * (d - c + 150) / 150, 0.0, 1.0
        if c < d <= c + 400:
            return 90 + 210 * (d - c) / 400, 1.0, 0.0
    return 300.0, 1.0, 0.0


def drive(fmt):
    """Seven laps: a flashback on lap 3, a safety car on lap 4, a pit stop for softs after lap 5."""
    out, lap, d, t, last_ms, history = [], 1, -50.0, 0.0, 0, []
    age, compound, flashed = 0, 17, False
    while lap <= 7:
        if lap == 3 and not flashed and d > 2000:
            d, t = history[-2 * HZ]  # rewind 2 s
            flashed = True
        history.append((d, t))
        v, thr, brake = speed_at(d)
        pit = int((lap == 5 and d > TRACK - 200) or (lap == 6 and d < 200))
        out += frame(fmt, lap, int(t * 1000), last_ms, d, v, thr, brake, pit, age, compound, int(lap == 4))
        d += v / 3.6 / HZ
        t += 1 / HZ
        if d >= TRACK:
            lap, d, last_ms, t, history = lap + 1, d - TRACK, int(t * 1000), 0.0, []
            age, compound = (0, 16) if lap == 6 else (age + 1, compound)
    out += frame(fmt, lap, int(t * 1000), last_ms, d, *speed_at(d), 0, age, compound, 0)
    return out


@pytest.mark.parametrize("fmt", [2023, 2024, 2025])
def test_recorder_writes_uploadable_laps_and_stints(tmp_path, fmt):
    rec = Recorder(tmp_path)
    for p in drive(fmt):
        rec.handle(p)
    (folder,) = tmp_path.iterdir()
    assert folder.name.endswith("_silverstone")

    laps = sorted(folder.glob("lap*.csv"))
    assert [p.name[:5] for p in laps] == ["lap01", "lap02", "lap03", "lap04", "lap07"]  # no in/out laps
    for p in laps:
        df, warnings = parse_telemetry(p.read_bytes())
        assert not warnings and df["Distance"].max() > TRACK - 50 and df["Brake"].any()
        with p.open() as f:
            rows = list(csv.DictReader(f))
        times, dists = [float(r["Time"]) for r in rows], [float(r["Distance"]) for r in rows]
        assert np.all(np.diff(times) > 0) and np.all(np.diff(dists) > 0)  # the flashback left no rewound samples

    stints, _ = parse_stints((folder / "stints.csv").read_bytes())
    assert stints["Lap"].tolist() == [1, 2, 3, 4, 5, 6, 7]
    assert stints["Green"].tolist() == [0, 1, 1, 0, 0, 0, 1]  # lap 1, safety car, in and out laps
    assert stints["Compound"].tolist() == ["MEDIUM"] * 5 + ["SOFT"] * 2
    assert stints["TyreLife"].tolist() == [1, 2, 3, 4, 5, 1, 2]
    assert stints["Stint"].tolist() == [1] * 5 + [2] * 2
    assert stints["LapTime"].between(55, 70).all()
    assert "Silverstone" in (folder / "session.txt").read_text()
