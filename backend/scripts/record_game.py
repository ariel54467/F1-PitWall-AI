"""Record your own laps from the EA SPORTS F1 game (F1 23, F1 24, F1 25) as CSVs this app reads.

The game streams live telemetry over UDP. Turn it on in the game under Settings > Telemetry Settings:

    UDP Telemetry       On
    UDP Broadcast Mode  Off
    UDP IP Address      127.0.0.1 if the game runs on this PC; on a console, this PC's IP on your network
    UDP Port            20777
    UDP Send Rate       60
    UDP Format          the newest the game offers (2025 on F1 25)

Then start the recorder and drive:

    python -m scripts.record_game                 # saves to backend/data/game/
    python -m scripts.record_game --port 20777 --out my_laps

Each session gets its own folder:
  lap07_1-27.512.csv   one per complete lap of your car: upload it on Driving coach or ERS. Besides the
                       columns the app reads, it keeps every channel the game sends for your car: brake
                       pressure, steering, RPM, DRS, tyre surface/core temperatures, brake temperatures,
                       tyre pressures, the surface under each wheel, wheel slip, g-forces, battery and fuel
  stints.csv           one row per lap: upload it on Tyre strategy > Upload your stints
  session.txt          circuit, race length and temperatures to enter next to the stints upload
In and out laps get no lap file. In stints.csv, laps under a safety car, VSC or yellow flag, in and
out laps, and lap 1 have Green = 0, so the tyre analysis skips them. Stop with Ctrl+C.

Only Python's standard library is used, so this also runs without the app's virtual environment.
"""
from __future__ import annotations

import argparse
import csv
import socket
import struct
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import median_low

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "data" / "game"

HEADER = struct.Struct("<HBBBBBQfIIBB")  # 29 bytes, the same in F1 23, 24 and 25
N_CARS = 22
MOTION, SESSION, LAP_DATA, CAR_TELEMETRY, CAR_STATUS, CAR_DAMAGE, MOTION_EX = 0, 1, 2, 6, 7, 10, 13
BRAKE_ON = 0.10  # brake pedal above 10% counts as braking, the threshold the upload parser uses

# Every per-car packet is the header, one record per car, then a few bytes about the player
# ("trailer"). Only fields near the start of a record are read, so a game that appends fields to
# a record still works. Offsets are bytes from the start of the player's record.
TRAILER = {MOTION: 0, LAP_DATA: 2, CAR_TELEMETRY: 3, CAR_STATUS: 0, CAR_DAMAGE: 0}
MOTION_POS = struct.Struct("<fff")         # world position X, Y (up), Z
MOTION_G = struct.Struct("<ff")            # at 36: lateral and longitudinal g-force
TELEMETRY = struct.Struct("<HfffBb")       # speed km/h, throttle 0-1, steer, brake 0-1, clutch, gear
# The whole 60-byte record: ..., RPM, DRS, rev lights (2 fields), brake temperatures [4] (C), tyre
# surface [4] and inner (core) [4] temperatures (C), engine temperature, tyre pressures [4] (psi),
# surface type under each wheel [4]
TELEMETRY_FULL = struct.Struct("<HfffBbHBBH4H4B4BH4f4B")
STATUS_TYRES = struct.Struct("<BBb")       # at 26: visual tyre compound, tyre age in laps, FIA flag
STATUS_FUEL = struct.Struct("<fff")        # at 5: fuel in tank (kg), capacity (kg), fuel left in laps (the MFD value)
STATUS_ERS = struct.Struct("<fB")          # at 37: battery energy (J), deploy mode
MOTION_EX_SLIP = struct.Struct("<4f")      # player only, at 64 after the header: wheel slip ratio [4]
# Every per-wheel array in the game is in this order.
WHEELS = ("RL", "RR", "FL", "FR")
# Channels kept in the lap CSVs after the ones the app reads (Distance ... nGear, X, Y).
EXTRA_COLS = (["BrakePressure", "Steer", "RPM", "DRS"]
              + [f"{name}{w}" for name in ("TyreSurface", "TyreInner", "BrakeTemp", "TyrePressure", "Surface", "SlipRatio")
                 for w in WHEELS]
              + ["GLat", "GLong", "ERS", "Fuel"])
# Lap records grew from 50 bytes (F1 23) to 57 (F1 24, F1 25), with new fields in the middle.
LAP_LAYOUTS = {
    50: {"last_ms": (0, "I"), "current_ms": (4, "I"), "lap_distance": (18, "f"),
         "lap_num": (31, "B"), "pit_status": (32, "B"), "invalid": (35, "B")},
    57: {"last_ms": (0, "I"), "current_ms": (4, "I"), "lap_distance": (20, "f"),
         "lap_num": (33, "B"), "pit_status": (34, "B"), "invalid": (37, "B")},
}
SESSION_FIELDS = {"track_temp": (1, "b"), "air_temp": (2, "b"), "total_laps": (3, "B"),
                  "track_length": (4, "H"), "track_id": (7, "b"), "safety_car": (124, "B")}

COMPOUNDS = {16: "SOFT", 17: "MEDIUM", 18: "HARD", 7: "INTERMEDIATE", 8: "WET"}
TRACKS = ["Melbourne", "Paul Ricard", "Shanghai", "Sakhir", "Catalunya", "Monaco", "Montreal",
          "Silverstone", "Hockenheim", "Hungaroring", "Spa", "Monza", "Singapore", "Suzuka",
          "Abu Dhabi", "Austin", "Interlagos", "Spielberg", "Sochi", "Mexico City", "Baku",
          "Sakhir Short", "Silverstone Short", "Austin Short", "Suzuka Short", "Hanoi", "Zandvoort",
          "Imola", "Portimao", "Jeddah", "Miami", "Las Vegas", "Lusail"]


def fmt_time(t: float, sep: str = ":") -> str:
    return f"{int(t // 60)}{sep}{t % 60:06.3f}"


def read_fields(data: bytes, base: int, fields: dict) -> dict:
    return {k: struct.unpack_from("<" + f, data, base + off)[0] for k, (off, f) in fields.items()}


# Writing the files. Shared with scripts/import_pacedex.py. A sample is
# (distance m, lap time s, speed km/h, throttle 0-100, brake 0/1, gear, x, y), in time order,
# optionally followed by one value per EXTRA_COLS channel.

def trim_lap(samples: list, lap_time: float, length: float) -> tuple[list, bool]:
    """The lap's samples without strays from around the line, and whether they cover the whole lap."""
    far = max((s[0] for s in samples), default=0.0)
    # Around the line the lap distance and the lap number don't always change on the same frame:
    # drop end-of-lap distances at the start of the lap and start-of-lap distances at the end.
    half = (length or far) / 2
    samples = [s for s in samples
               if not (s[1] < 0.25 * lap_time and s[0] > half) and not (s[1] > 0.75 * lap_time and s[0] < half)]
    far = max((s[0] for s in samples), default=0.0)
    complete = bool(samples) and samples[0][0] < 50 and (far > length - 50 if length else far > 1000)
    if complete and length:
        # The car was on the line at 0 s and again at the official lap time: pin both ends there, so the
        # file runs line to line and its lap time is exact rather than a few samples short.
        inner = [s for s in samples if 0 < s[0] < length and 0 < s[1] < lap_time]
        if inner:
            samples = [(0.0, 0.0, *inner[0][2:]), *inner, (float(length), round(lap_time, 3), *inner[-1][2:])]
    return samples, complete


def save_lap(folder: Path, num: int, lap_time: float, invalid: bool, pit: bool, complete: bool,
             samples: list) -> bool:
    """Write one lap's telemetry CSV if it is a whole lap that is not an in or out lap. Says so either way."""
    line = f"Lap {num:>2}  {fmt_time(lap_time)}"
    if pit:
        print(f"{line}  in or out lap: in stints.csv only")
        return False
    if not complete:
        print(f"{line}  only part of this lap was recorded: in stints.csv only")
        return False
    path = folder / f"lap{num:02d}_{fmt_time(lap_time, '-')}{'_invalid' if invalid else ''}.csv"
    with_xy = all(s[6] is not None for s in samples)
    extra = all(len(s) == 8 + len(EXTRA_COLS) for s in samples)
    cols = (["Distance", "Time", "Speed", "Throttle", "Brake", "nGear"] + (["X", "Y"] if with_xy else [])
            + (EXTRA_COLS if extra else []))
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows((*s[:6], *(s[6:8] if with_xy else ()), *(s[8:] if extra else ())) for s in samples)
    print(f"{line}  {'(invalid, track limits)  ' if invalid else ''}-> {path}")
    return True


def write_stints(folder: Path, laps: list[dict], session: dict) -> None:
    """stints.csv from one dict per lap (Lap, Compound, TyreLife, LapTime, Green), plus session.txt."""
    stint, prev, rows = 0, None, []
    for r in laps:
        if prev is None or r["Compound"] != prev["Compound"] or (
                r["TyreLife"] != "" and prev["TyreLife"] != "" and r["TyreLife"] < prev["TyreLife"]):
            stint += 1
        rows.append({"Lap": r["Lap"], "Stint": stint, **{k: r[k] for k in ("Compound", "TyreLife", "LapTime", "Green")}})
        prev = r
    with (folder / "stints.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["Lap", "Stint", "Compound", "TyreLife", "LapTime", "Green"])
        w.writeheader()
        w.writerows(rows)
    if session:
        (folder / "session.txt").write_text(
            f"Circuit: {session['track']}\nTrack length: {session['track_length']} m\n"
            f"Race length: {session['total_laps']} laps\nTrack temperature: {session['track_temp']} C\n"
            f"Air temperature: {session['air_temp']} C\n")


@dataclass
class Lap:
    """What the recorder saw of the lap being driven."""
    num: int
    samples: list = field(default_factory=list)  # (distance, time, speed, throttle, brake, gear, x, y)
    compounds: list = field(default_factory=list)
    ages: list = field(default_factory=list)
    pit: bool = False
    neutralised: bool = False
    yellow: bool = False


class Recorder:
    def __init__(self, out: Path):
        self.out = out
        self.warned: set = set()
        self.seen = False
        self.session_uid = None
        self._reset()

    def _reset(self) -> None:
        self.session: dict = {}
        self.folder: Path | None = None
        self.started = datetime.now()
        self.lap: Lap | None = None
        self.last: dict | None = None  # the player's latest lap record
        self.pos: tuple | None = None
        self.rows: list[dict] = []
        self.saved = 0
        # The player's latest values of the other channels (see EXTRA_COLS), from whichever packet
        # carries them; None until the game has sent that packet.
        self.tel: tuple | None = None       # the full car-telemetry record (TELEMETRY_FULL)
        self.g: tuple | None = None         # lateral, longitudinal g
        self.slip: tuple | None = None      # wheel slip ratio per wheel
        self.fuel: tuple | None = None      # STATUS_FUEL
        self.ers: tuple | None = None       # STATUS_ERS

    def _warn_once(self, key, msg: str) -> None:
        if key not in self.warned:
            self.warned.add(key)
            print(f"! {msg}")

    def _record(self, data: bytes, pid: int, player: int, min_size: int) -> tuple[int, int] | None:
        """(offset, size) of the player's record in a per-car packet, or None if it doesn't fit."""
        stride, rest = divmod(len(data) - HEADER.size - TRAILER[pid], N_CARS)
        if rest or stride < min_size:
            self._warn_once(pid, f"Packet {pid} has an unexpected size ({len(data)} bytes), so it is ignored. "
                                 "Set UDP Format to the newest the game offers.")
            return None
        return HEADER.size + stride * player, stride

    def handle(self, data: bytes) -> None:
        if len(data) < HEADER.size:
            return
        fmt, *_, pid, uid, _t, _frame, _oframe, player, _second = HEADER.unpack_from(data)
        if fmt < 2023:
            self._warn_once("format", f"The game sends the {fmt} UDP format. Set UDP Format to 2023 or newer.")
            return
        if player >= N_CARS:  # spectating
            return
        self.seen = True
        if uid != self.session_uid:
            if self.session_uid is not None:
                self._end_session()
            self.session_uid = uid
            self._reset()

        if pid == SESSION and len(data) >= HEADER.size + 125:
            self._on_session(read_fields(data, HEADER.size, SESSION_FIELDS))
        elif pid == LAP_DATA:
            rec = self._record(data, pid, player, 50)
            if rec:
                layout = LAP_LAYOUTS[50] if rec[1] == 50 else LAP_LAYOUTS[57] if rec[1] >= 57 else None
                if layout is None:
                    self._warn_once("lap", f"Unknown lap data layout ({len(data)} bytes); laps can't be recorded.")
                else:
                    self._on_lap(read_fields(data, rec[0], layout))
        elif pid == MOTION:
            rec = self._record(data, pid, player, MOTION_POS.size)
            if rec:
                x, _up, z = MOTION_POS.unpack_from(data, rec[0])
                self.pos = (round(x, 2), round(z, 2))  # the ground plane is X/Z
                if rec[1] >= 36 + MOTION_G.size:
                    self.g = MOTION_G.unpack_from(data, rec[0] + 36)
        elif pid == MOTION_EX and len(data) >= HEADER.size + 64 + MOTION_EX_SLIP.size:
            self.slip = MOTION_EX_SLIP.unpack_from(data, HEADER.size + 64)
        elif pid == CAR_TELEMETRY:
            rec = self._record(data, pid, player, TELEMETRY.size)
            if rec:
                if rec[1] >= TELEMETRY_FULL.size:
                    self.tel = TELEMETRY_FULL.unpack_from(data, rec[0])
                self._on_telemetry(*TELEMETRY.unpack_from(data, rec[0]))
        elif pid == CAR_STATUS:
            rec = self._record(data, pid, player, 26 + STATUS_TYRES.size)
            if rec and rec[1] >= 37 + STATUS_ERS.size:
                self.fuel = STATUS_FUEL.unpack_from(data, rec[0] + 5)
                self.ers = STATUS_ERS.unpack_from(data, rec[0] + 37)
            if rec and self.lap:
                compound, age, flag = STATUS_TYRES.unpack_from(data, rec[0] + 26)
                self.lap.compounds.append(COMPOUNDS.get(compound, "UNKNOWN"))
                self.lap.ages.append(age)
                self.lap.yellow |= flag == 3

    def _on_session(self, s: dict) -> None:
        first = not self.session
        tid = s["track_id"]
        s["track"] = TRACKS[tid] if 0 <= tid < len(TRACKS) else f"Track {tid}"
        self.session = s
        if first:
            print(f"Session at {s['track']} ({s['track_length']} m, {s['total_laps']} laps), "
                  f"track {s['track_temp']} C, air {s['air_temp']} C")

    def _on_lap(self, rec: dict) -> None:
        prev, self.last = self.last, rec
        lap = self.lap
        if lap is None or rec["lap_num"] != lap.num:
            if lap is not None and prev is not None and rec["lap_num"] == lap.num + 1 and rec["last_ms"] > 0:
                self._finish(lap, rec["last_ms"] / 1000, bool(prev["invalid"]))
            elif lap is not None and rec["lap_num"] < lap.num:  # flashback back across the line
                self.rows = [r for r in self.rows if r["Lap"] < rec["lap_num"]]
            self.lap = Lap(rec["lap_num"])
        elif prev is not None and rec["current_ms"] < prev["current_ms"]:
            # Flashback or lap restart: the lap timer went back, so drop what was driven after that point.
            t = rec["current_ms"] / 1000
            lap.samples = [s for s in lap.samples if s[1] < t]
            if not lap.samples:
                self.lap = Lap(rec["lap_num"])
        self.lap.pit |= rec["pit_status"] != 0
        # Marked here rather than when the session packet arrives, so a safety car that comes out as a
        # lap ends lands on the new lap: 1 safety car, 2 VSC, 3 formation lap.
        self.lap.neutralised |= self.session.get("safety_car", 0) != 0

    def _on_telemetry(self, speed, throttle, steer, brake, _clutch, gear) -> None:
        if self.lap is None or self.last is None:
            return
        d, t = self.last["lap_distance"], self.last["current_ms"] / 1000
        if d < 0 or (self.lap.samples and t <= self.lap.samples[-1][1]):  # before the line, or paused
            return
        x, y = self.pos or (None, None)
        self.lap.samples.append((round(d, 2), t, speed, round(100 * throttle, 1), int(brake > BRAKE_ON), gear, x, y,
                                 *self._extras(steer, brake)))

    def _extras(self, steer: float, brake: float) -> tuple:
        """This instant's value of every EXTRA_COLS channel (None where the game hasn't sent it)."""
        none4 = (None,) * 4
        tel = self.tel
        temps = (*tel[14:18], *tel[18:22], *tel[10:14], *(round(p, 2) for p in tel[23:27]), *tel[27:31]) if tel else (None,) * 20
        slip = tuple(round(s, 3) for s in self.slip) if self.slip else none4
        g = tuple(round(v, 3) for v in self.g) if self.g else (None, None)
        ers = round(self.ers[0] / 1e6, 3) if self.ers else None    # MJ
        fuel = round(self.fuel[0], 2) if self.fuel else None
        return (round(100 * brake, 1), round(steer, 3), tel[6] if tel else None, tel[7] if tel else None,
                *temps, *slip, *g, ers, fuel)

    def _finish(self, lap: Lap, lap_time: float, invalid: bool) -> None:
        samples, complete = trim_lap(lap.samples, lap_time, self.session.get("track_length") or 0)
        green = complete and not (lap.pit or lap.neutralised or lap.yellow or lap.num == 1)
        row = {"Lap": lap.num, "Compound": Counter(lap.compounds).most_common(1)[0][0] if lap.compounds else "UNKNOWN",
               "TyreLife": median_low(lap.ages) + 1 if lap.ages else "", "LapTime": round(lap_time, 3), "Green": int(green)}
        self.rows.append(row)
        write_stints(self._folder(), self.rows, self.session)
        if save_lap(self._folder(), lap.num, lap_time, invalid, lap.pit, complete, samples):
            self.saved += 1
        self._lap_done(lap, row, samples, complete, invalid)

    def _lap_done(self, lap: Lap, row: dict, samples: list, complete: bool, invalid: bool) -> None:
        """Called after each timed lap is saved. Does nothing here; the app's live race engineer
        (app/live/game.py) builds on this class and hooks in."""

    def _folder(self) -> Path:
        if self.folder is None:
            track = self.session.get("track", "unknown").lower().replace(" ", "-")
            self.folder = self.out / f"{self.started:%Y-%m-%d_%H%M%S}_{track}"
            self.folder.mkdir(parents=True, exist_ok=True)
        return self.folder

    def _end_session(self) -> None:
        if self.rows:
            print(f"Session over: {len(self.rows)} laps timed, {self.saved} lap files in {self._folder()}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Record laps from the EA SPORTS F1 game as CSVs for PitWall AI.")
    ap.add_argument("--port", type=int, default=20777, help="UDP port set in the game (default 20777)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"folder for the CSVs (default {DEFAULT_OUT})")
    args = ap.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind(("0.0.0.0", args.port))  # all interfaces, so a console on the network reaches it too
    except OSError as exc:
        raise SystemExit(f"Can't listen on UDP port {args.port} ({exc}). Another telemetry app may be using it: "
                         "close it, or pick another port here (--port) and in the game.") from exc
    sock.settimeout(1.0)  # wake up every second, which also lets Ctrl+C through on Windows
    rec = Recorder(args.out)
    print(f"Listening on UDP port {args.port}, saving to {args.out}. Go and drive. Ctrl+C stops.")
    idle = 0
    try:
        while True:
            try:
                data, _ = sock.recvfrom(4096)
            except TimeoutError:
                idle += 1
                if idle == 15 and not rec.seen:
                    print("Nothing from the game yet. Check Settings > Telemetry Settings in the game "
                          f"(UDP Telemetry On, port {args.port}, the right IP), and allow Python through the "
                          "Windows firewall if it asked.")
                continue
            rec.handle(data)
    except KeyboardInterrupt:
        rec._end_session()
        print("Stopped.")


if __name__ == "__main__":
    main()
