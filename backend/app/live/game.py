"""Everything the EA SPORTS F1 game (F1 23, 24, 25) says about a session, decoded live.

scripts/record_game.py already turns the UDP packets into laps (and writes the CSVs, with every
channel of your car). LiveRecorder builds on it with what a pit wall watches: every car's
position, gap, tyres, pit stops and lap times, who is in which team, your tyre wear and damage,
fuel and battery, flags, the weather forecast and race events (penalties, retirements, the
fastest lap) and the wheel buttons you mapped to "UDP Action". It reports each finished lap
and each new session to `on_event`.

Offsets are from the game's published UDP specifications. Lap-data records grew from 50 bytes
(F1 23) to 57 (F1 24, F1 25) and car-damage records from 42 to 46 (F1 25), with fields moved;
the record size tells the layouts apart, as in record_game.py.
"""
from __future__ import annotations

import struct
from statistics import median
from typing import Callable

from scripts.record_game import (CAR_DAMAGE, CAR_STATUS, COMPOUNDS, HEADER, LAP_DATA, N_CARS, SESSION, WHEELS,
                                 Recorder, read_fields)

PARTICIPANTS, EVENT = 4, 3

CAR_LAP = {   # per-car lap-data fields, by record size
    50: {"last_ms": (0, "I"), "delta_ms": (14, "H"), "lap_distance": (18, "f"), "position": (30, "B"),
         "lap_num": (31, "B"), "pit_status": (32, "B"), "stops": (33, "B"), "sector": (34, "B"),
         "invalid": (35, "B"), "penalties": (36, "B"), "warnings": (37, "B"), "cc_warnings": (38, "B"),
         "driver_status": (42, "B"), "result_status": (43, "B")},
    57: {"last_ms": (0, "I"), "delta_ms": (14, "H"), "delta_min": (16, "B"), "lap_distance": (20, "f"),
         "position": (32, "B"), "lap_num": (33, "B"), "pit_status": (34, "B"), "stops": (35, "B"),
         "sector": (36, "B"), "invalid": (37, "B"), "penalties": (38, "B"), "warnings": (39, "B"),
         "cc_warnings": (40, "B"), "driver_status": (44, "B"), "result_status": (45, "B")},
}
DAMAGE_WEAR = struct.Struct("<4f4B")        # tyre wear % [4], tyre damage % [4]
FORECAST = struct.Struct("<BBBbbbbB")      # session type, minutes ahead, weather, track/air temps (+changes), rain %

WEATHER = {0: "Clear", 1: "Light cloud", 2: "Overcast", 3: "Light rain", 4: "Heavy rain", 5: "Storm"}
SAFETY_CAR = {0: None, 1: "SC", 2: "VSC", 3: "Formation lap"}
ERS_MODE = {0: "None", 1: "Medium", 2: "Hotlap", 3: "Overtake"}
_PRACTICE = {1: "Practice 1", 2: "Practice 2", 3: "Practice 3", 4: "Short practice", 5: "Q1", 6: "Q2", 7: "Q3",
             8: "Short qualifying", 9: "One-shot qualifying"}
SESSION_TYPES = {   # the numbering changed in F1 24, when sprint shootouts got their own types
    2023: {**_PRACTICE, 10: "Race", 11: "Race 2", 12: "Race 3", 13: "Time trial"},
    2024: {**_PRACTICE, 10: "Sprint shootout 1", 11: "Sprint shootout 2", 12: "Sprint shootout 3",
           13: "Short sprint shootout", 14: "One-shot sprint shootout", 15: "Race", 16: "Race 2", 17: "Race 3",
           18: "Time trial"},
}
TEAMS = {0: "Mercedes", 1: "Ferrari", 2: "Red Bull Racing", 3: "Williams", 4: "Aston Martin", 5: "Alpine",
         6: "RB", 7: "Haas", 8: "McLaren", 9: "Sauber"}
# Game track name -> the tyre model's circuit name, where they differ (others are the same).
CIRCUITS = {"Monaco": "Monte Carlo", "Spa": "Spa-Francorchamps", "Abu Dhabi": "Yas Marina Circuit"}
INFRINGEMENTS = {4: "a collision", 7: "cutting a corner", 11: "ignoring blue flags", 12: "ignoring yellow flags",
                 17: "pit lane speeding", 25: "cutting a corner", 26: "running wide", 34: "a jump start",
                 36: "overtaking under the safety car", 37: "exceeding the safety car pace",
                 38: "exceeding the VSC pace"}


def session_type_name(fmt: int | None, code: int | None) -> str:
    table = SESSION_TYPES[2023 if fmt == 2023 else 2024]
    return table.get(code, "Unknown session") if code is not None else "Unknown session"


def is_race(fmt: int | None, code: int | None) -> bool:
    return session_type_name(fmt, code).startswith("Race")


def _new_car() -> dict:
    return {"position": 0, "lap": 0, "lap_distance": 0.0, "last_lap": None, "gap_ahead": None, "pit_status": 0,
            "stops": 0, "result_status": 0, "driver_status": 0, "compound": None, "tyre_age": None, "name": None,
            "team_id": None, "my_team": False, "number": None, "ai": True, "laps": []}


class LiveRecorder(Recorder):
    """The recorder, plus the live state of the whole session (see the module docstring)."""

    def __init__(self, out, on_event: Callable[[dict], None] | None = None):
        self.on_event = on_event or (lambda ev: None)
        super().__init__(out)

    def _reset(self) -> None:
        super()._reset()
        self.fmt: int | None = None
        self.player: int | None = None
        self.session_time = 0.0
        self.cars = [_new_car() for _ in range(N_CARS)]
        self.info: dict = {}          # session extras: weather, session type, forecast, game's pit window
        self.me: dict = {}            # the player's lap-data fields (penalties, warnings, sector...)
        self.wear: tuple | None = None
        self.tyre_damage: tuple | None = None
        self.wings: dict | None = None
        self.flag = 0                 # the player's FIA flag: 0 none, 1 green, 2 blue, 3 yellow
        self.lap_start: dict[int, dict] = {}   # lap number -> fuel, wear and session time at its start
        self.events: list[dict] = []           # race events (penalties, retirements...) not yet read

    # ------------------------------------------------------------------ decoding
    def handle(self, data: bytes) -> None:
        if len(data) < HEADER.size:
            return
        fmt, *_, pid, uid, t, _frame, _oframe, player, _second = HEADER.unpack_from(data)
        new_session = uid != self.session_uid
        lap_before = self.lap.num if self.lap else None
        super().handle(data)
        if fmt < 2023 or player >= N_CARS:
            return
        if new_session:
            self.on_event({"type": "session"})
        self.fmt, self.player, self.session_time = fmt, player, t
        if pid == SESSION:
            self._on_session_extra(data)
        elif pid == LAP_DATA:
            self._on_cars_lap(data, player)
        elif pid == CAR_STATUS:
            self._on_cars_status(data, player)
        elif pid == CAR_DAMAGE:
            self._on_damage(data, player)
        elif pid == PARTICIPANTS:
            self._on_participants(data)
        elif pid == EVENT:
            self._on_event_packet(data, player)
        if self.lap and self.lap.num != lap_before:
            self.lap_start[self.lap.num] = {"fuel": self.fuel[0] if self.fuel else None,
                                            "wear": list(self.wear) if self.wear else None, "time": t}

    def _stride(self, data: bytes, trailer: int, header_extra: int = 0) -> int:
        stride, rest = divmod(len(data) - HEADER.size - header_extra - trailer, N_CARS)
        return 0 if rest else stride

    def _on_session_extra(self, data: bytes) -> None:
        b = HEADER.size
        if len(data) < b + 127:
            return
        weather, stype = data[b], data[b + 6]
        forecast = []
        for i in range(min(data[b + 126], 64)):
            off = b + 127 + i * FORECAST.size
            if off + FORECAST.size > len(data):
                break
            st, minutes, w, track_t, _dt, air_t, _da, rain = FORECAST.unpack_from(data, off)
            if st == stype:
                forecast.append({"minutes": minutes, "weather": WEATHER.get(w, str(w)), "code": w,
                                 "rain": rain, "track_temp": track_t, "air_temp": air_t})
        ideal_at = 589 if self.fmt == 2023 else 653   # after 56 (F1 23) or 64 forecast samples
        window = None
        if len(data) >= b + ideal_at + 2 and data[b + ideal_at]:
            window = {"ideal": data[b + ideal_at], "latest": data[b + ideal_at + 1]}
        self.info = {"weather": WEATHER.get(weather, str(weather)), "weather_code": weather, "session_type": stype,
                     "forecast": forecast, "pit_window": window}

    def _on_cars_lap(self, data: bytes, player: int) -> None:
        stride = self._stride(data, 2)
        layout = CAR_LAP[50] if stride == 50 else CAR_LAP[57] if stride >= 57 else None
        if layout is None:
            return
        for i, car in enumerate(self.cars):
            f = read_fields(data, HEADER.size + stride * i, layout)
            if f["lap_num"] > car["lap"] and f["last_ms"] > 0 and car["lap"] > 0:
                car["laps"].append(f["last_ms"] / 1000)        # this car just finished a lap
                del car["laps"][:-10]
                car["last_lap"] = f["last_ms"] / 1000
            car.update(position=f["position"], lap=f["lap_num"], lap_distance=f["lap_distance"],
                       pit_status=f["pit_status"], stops=f["stops"], result_status=f["result_status"],
                       driver_status=f["driver_status"],
                       gap_ahead=(f.get("delta_min", 0) * 60 + f["delta_ms"] / 1000) if f["position"] > 1 else None)
            if i == player:
                self.me = f

    def _on_cars_status(self, data: bytes, player: int) -> None:
        stride = self._stride(data, 0)
        if stride < 29:
            return
        for i, car in enumerate(self.cars):
            off = HEADER.size + stride * i
            car["compound"] = COMPOUNDS.get(data[off + 26], "UNKNOWN")
            car["tyre_age"] = data[off + 27]
        self.flag = struct.unpack_from("<b", data, HEADER.size + stride * player + 28)[0]

    def _on_damage(self, data: bytes, player: int) -> None:
        stride = self._stride(data, 0)
        if stride < 42:
            return
        off = HEADER.size + stride * player
        v = DAMAGE_WEAR.unpack_from(data, off)
        self.wear, self.tyre_damage = v[:4], v[4:]
        wing = off + (28 if stride >= 46 else 24)     # F1 25 added tyre blisters [4] before the wings
        self.wings = {"front_left": data[wing], "front_right": data[wing + 1], "rear": data[wing + 2]}

    def _on_participants(self, data: bytes) -> None:
        stride = self._stride(data, 0, header_extra=1)
        if stride < 40:
            return
        for i, car in enumerate(self.cars):
            off = HEADER.size + 1 + stride * i
            raw = data[off + 7:off + 7 + min(32, stride - 7)]
            car.update(ai=bool(data[off]), team_id=data[off + 3], my_team=bool(data[off + 4]), number=data[off + 5],
                       name=raw.split(b"\0", 1)[0].decode("utf-8", "replace").strip() or None)

    def _on_event_packet(self, data: bytes, player: int) -> None:
        b = HEADER.size
        if len(data) < b + 4:
            return
        code = data[b:b + 4].decode("ascii", "replace")
        d = data[b + 4:]
        ev = None
        if code == "FTLP" and len(d) >= 5:
            ev = {"code": code, "car": d[0], "time": struct.unpack_from("<f", d, 1)[0]}
        elif code == "RTMT" and len(d) >= 1:
            ev = {"code": code, "car": d[0]}
        elif code == "PENA" and len(d) >= 7:
            ev = {"code": code, "type": d[0], "infringement": d[1], "car": d[2], "other": d[3], "time": d[4],
                  "lap": d[5]}
        elif code in ("CHQF", "SCAR", "LGOT"):
            ev = {"code": code}
        elif code == "BUTN" and len(d) >= 4:     # buttons held, incl. the "UDP Action" ones (answers.WHEEL)
            ev = {"code": code, "buttons": struct.unpack_from("<I", d, 0)[0]}
        if ev:
            ev["at"] = self.session_time
            self.events.append(ev)
            del self.events[:-50]

    # ------------------------------------------------------------------ lap events
    def _lap_done(self, lap, row, samples, complete, invalid) -> None:
        start = self.lap_start.pop(lap.num, {})
        self.on_event({
            "type": "lap", "lap": lap.num, "time": row["LapTime"], "compound": row["Compound"],
            "tyre_life": row["TyreLife"] if row["TyreLife"] != "" else None, "green": bool(row["Green"]),
            "invalid": invalid, "pit": lap.pit, "neutralised": lap.neutralised, "complete": complete,
            "samples": samples, "fuel_start": start.get("fuel"), "fuel_end": self.fuel[0] if self.fuel else None,
            "wear_start": start.get("wear"), "wear_end": list(self.wear) if self.wear else None,
            "position": self.me.get("position"), "context": self.context(),
        })

    # ------------------------------------------------------------------ views
    def context(self) -> dict:
        """The session as the strategy needs it."""
        s, track = self.session, self.session.get("track")
        stype = self.info.get("session_type")
        return {"track": track, "circuit": CIRCUITS.get(track, track), "total_laps": s.get("total_laps"),
                "track_length": s.get("track_length"), "track_temp": s.get("track_temp"),
                "air_temp": s.get("air_temp"), "safety_car": SAFETY_CAR.get(s.get("safety_car", 0)),
                "session": session_type_name(self.fmt, stype), "is_race": is_race(self.fmt, stype),
                "season": self.fmt, "weather_code": self.info.get("weather_code")}

    def teammate(self) -> int | None:
        """The other car of the player's team (None if there isn't one, e.g. time trial)."""
        if self.player is None:
            return None
        team = self.cars[self.player]["team_id"]
        if team is None:
            return None
        return next((i for i, c in enumerate(self.cars) if i != self.player and c["team_id"] == team
                     and c["result_status"] >= 2), None)

    def car_by_position(self, position: int) -> int | None:
        return next((i for i, c in enumerate(self.cars) if c["position"] == position and c["result_status"] in (2, 3)),
                    None)

    def car_view(self, i: int | None) -> dict | None:
        if i is None:
            return None
        c = self.cars[i]
        team = "My Team" if c["my_team"] else TEAMS.get(c["team_id"], f"Team {c['team_id']}") if c["team_id"] is not None else None
        return {"index": i, "name": c["name"] or f"Car {c['number'] or i + 1}", "team": team, "team_id": c["team_id"],
                "position": c["position"], "gap_ahead": c["gap_ahead"], "compound": c["compound"],
                "tyre_age": c["tyre_age"], "stops": c["stops"], "in_pit": c["pit_status"] != 0,
                "last_lap": c["last_lap"], "lap": c["lap"], "retired": c["result_status"] >= 4,
                # median of the last 3 laps: one in-lap or slow lap in traffic doesn't move it
                "pace": round(median(c["laps"][-3:]), 3) if len(c["laps"]) >= 2 else None}

    def snapshot(self) -> dict:
        """The live state for the UI (and for the engineer's checks)."""
        p = self.player
        tel, me = self.tel, self.me
        cars = [self.car_view(i) for i, c in enumerate(self.cars) if c["result_status"] >= 2 and c["position"]]
        cars.sort(key=lambda c: c["position"])
        lap = self.lap
        sample = lap.samples[-1] if lap and lap.samples else None
        wheels = lambda vals: dict(zip(WHEELS, vals)) if vals is not None else None  # noqa: E731
        return {
            "context": self.context(), "fmt": self.fmt, "session_time": round(self.session_time, 2),
            "info": self.info,
            "car": None if p is None else {
                "lap": lap.num if lap else None, "lap_distance": round(self.last["lap_distance"], 1) if self.last else None,
                "lap_time": self.last["current_ms"] / 1000 if self.last else None,
                "position": me.get("position"), "sector": (me.get("sector", 0) + 1) if me else None,
                "in_pit": bool(me.get("pit_status")), "lap_invalid": bool(me.get("invalid")),
                "penalties_s": me.get("penalties"), "warnings": me.get("warnings"), "cc_warnings": me.get("cc_warnings"),
                "speed": sample[2] if sample else None, "throttle": sample[3] if sample else None,
                "brake": round(100 * (tel[3] if tel else 0), 0), "gear": tel[5] if tel else None,
                "rpm": tel[6] if tel else None, "drs": bool(tel[7]) if tel else None,
                "compound": self.cars[p]["compound"], "tyre_age": self.cars[p]["tyre_age"],
                "tyre_wear": wheels([round(w, 1) for w in self.wear] if self.wear else None),
                "tyre_damage": wheels(self.tyre_damage), "tyre_surface": wheels(tel[14:18] if tel else None),
                "tyre_inner": wheels(tel[18:22] if tel else None), "brake_temp": wheels(tel[10:14] if tel else None),
                "tyre_pressure": wheels([round(x, 1) for x in tel[23:27]] if tel else None),
                "surface": wheels(tel[27:31] if tel else None), "wings": self.wings,
                "fuel_kg": round(self.fuel[0], 2) if self.fuel else None,
                "fuel_laps": round(self.fuel[2], 2) if self.fuel else None,
                "ers_pct": round(100 * self.ers[0] / 4e6, 1) if self.ers else None,
                "ers_mode": ERS_MODE.get(self.ers[1]) if self.ers else None,
                "flag": self.flag, "stops": self.cars[p]["stops"],
            },
            "cars": cars, "player": p, "teammate": self.teammate(),
        }
