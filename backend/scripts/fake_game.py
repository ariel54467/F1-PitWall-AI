"""Send a made-up race to PitWall AI the way the EA SPORTS F1 game would, to try the Live page
(or develop it) without the game:

    python -m scripts.fake_game                  # a 15-lap race in real time, to 127.0.0.1:20777
    python -m scripts.fake_game --speed 8        # eight times faster
    python -m scripts.fake_game --laps 12 --port 20778

Open the Live page first: it starts listening. The packets follow the F1 25 UDP format. The race
is synthetic: a simple track filed under Silverstone, 20 cars with invented names, your teammate
close behind and quicker for a few laps (so the pit wall can swap you), a safety car with both
team cars pitting, lock-ups, wheelspin, a trip onto the grass, tyre wear, brake temperatures and
rain in the forecast, and the driver asking the engineer from wheel buttons (UDP Actions).
tests/test_live.py drives the live engineer with the same race.
"""
from __future__ import annotations

import argparse
import math
import socket
import struct
import time

import numpy as np

FMT = 2025
HEADER = struct.Struct("<HBBBBBQfIIBB")
LAP = struct.Struct("<IIHBHBHBHBfffBBBBBBBBBBBBBBBHHBfB")       # 57 bytes
TELEMETRY = struct.Struct("<HfffBbHBBH4H4B4BH4f4B")              # 60
STATUS = struct.Struct("<BBBBBfffHHBBHBBBbfffBfffB")             # 55
MOTION = struct.Struct("<ffffffhhhhhhffffff")                    # 60
DAMAGE = struct.Struct("<4f4B4B4B18B")                           # 46
PARTICIPANT = struct.Struct("<BBBBBBB32sBBHBB12s")               # 57
SOFT, MEDIUM, HARD = 16, 17, 18
WEAR = {MEDIUM: (7.0, 7.4, 8.6, 8.0), HARD: (3.6, 3.8, 4.4, 4.1)}   # % per lap, RL RR FL FR
CORNERS = [(0.13, 95.0), (0.33, 165.0), (0.50, 75.0), (0.68, 215.0), (0.85, 120.0)]   # lap fraction, apex km/h
VMAX = 312.0
NAMES = ["YOU", "RIVERA", "KOWALSKI", "ITO", "MENSAH", "LARSEN", "OKAFOR", "DUBOIS", "SILVA", "NAKAMURA", "PETROV",
         "HUGHES", "ROSSI", "BAUER", "COSTA", "LINDQVIST", "MORENO", "WALSH", "KIM", "HALE"]
TEAM_OF = [8, 8, 2, 2, 1, 1, 0, 0, 4, 4, 5, 5, 3, 3, 6, 6, 7, 7, 9, 9]
START_ORDER = [2, 4, 6, 5, 0, 1, 7, 3, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]   # car index by grid slot


def _packet(pid: int, t: float, frame: int, body: bytes, uid: int = 0x5EED) -> bytes:
    return HEADER.pack(FMT, 25, 1, 0, 1, pid, uid, t, frame, frame, 0, 255) + body


def _corner_profile(d: float, length: float, early: list[float], loss: list[float], sc: bool):
    """Speed (km/h), throttle 0-1 and brake 0-1 at distance d, and which corner's braking zone it is in."""
    v, thr, brk, zone = VMAX, 1.0, 0.0, None
    for k, (frac, apex) in enumerate(CORNERS):
        c, vmin = frac * length, apex - loss[k]
        blen = 40 + (VMAX - vmin) * 0.55 + early[k]
        elen = (VMAX - vmin) * 1.6
        if c - blen <= d <= c:
            x = (d - (c - blen)) / blen
            vb = VMAX - (VMAX - vmin) * x
            if vb < v:
                v, thr, brk, zone = vb, 0.0, 1.0 if x < 0.6 else 1.0 - (x - 0.6) * 1.5, k
        elif c < d <= c + elen:
            x = (d - c) / elen
            ve = vmin + (VMAX - vmin) * x
            if ve < v:
                v, thr, brk = ve, min(1.0, 0.3 + x), 0.0
    if sc:
        v, thr, brk = min(v, 165.0), min(thr, 0.5), brk * 0.4
    return v, thr, brk, zone


def race(laps: int = 15, length: float = 4600.0, hz: int = 20, seed: int = 7, uid: int | None = None):
    """The race as (session time, packet) pairs. Each race is a new session (its own session id)."""
    rng = np.random.default_rng(seed)
    uid = uid if uid is not None else int(time.time() * 1000)
    packet = lambda pid, t, frame, body: _packet(pid, t, frame, body, uid)  # noqa: E731
    dt = 1.0 / hz
    sc_window = (7, 0.30, 9, 0.10)                 # safety car from lap 7 at 30% to lap 9 at 10%
    t = frame = 0
    lap, d, lap_t, last_ms = 1, -40.0, 0.0, 0
    compound, age, stops = MEDIUM, 0, 0
    wear = np.zeros(4)
    fuel = laps * 1.62 + 0.6
    brake_t = np.full(4, 420.0)
    order = list(START_ORDER)                      # car index by position - 1
    gaps = {i: 1.4 + 0.6 * rng.random() for i in range(20)}
    gaps[0], gaps[1], gaps[7] = 1.7, 0.7, 2.2
    last_laps = {i: 0 for i in range(20)}
    mate_stops = rival_stops = 0
    best = None
    events: list[bytes] = []
    early, loss = [0.0] * 5, [0.0] * 5
    session_body = bytes(724)
    # The driver asks from the wheel (buttons mapped to UDP Action n; 0 = released): gaps on lap 3,
    # the plan on lap 5, then "quiet please" on lap 11
    buttons = {(3, 0.50): 0x00200000, (3, 0.51): 0, (5, 0.30): 0x00100000, (5, 0.31): 0,
               (11, 0.20): 0x10000000, (11, 0.21): 0}

    def new_lap_mods():
        e = list(np.clip(rng.normal(0, 7, 5), -4, 22))
        deg = age * (0.45 if compound == MEDIUM else 0.3)
        lo = list(np.abs(rng.normal(0, 1.5, 5)) + deg)
        return e, lo

    early, loss = new_lap_mods()
    while lap <= laps:
        sc_on = (lap, d / length) >= sc_window[:2] and (lap, d / length) < sc_window[2:]
        pit_in = lap == 7 and d > length - 220
        pit_out = lap == 8 and d < 180
        v, thr, brk, zone = _corner_profile(max(d, 0.0), length, early, loss, sc_on)
        if pit_in or pit_out:
            v, thr, brk = min(v, 80.0), 0.3, 0.0
        soft_brake = lap in (4, 10) and zone == 2
        if soft_brake:
            brk *= 0.75
        x = max(d, 0.0) / length

        # Wheel slip, surfaces, temperatures
        slip = [0.02, 0.02, -0.01, -0.01]
        c3 = CORNERS[2][0] * length
        if lap in (3, 9) and zone == 2 and c3 - 45 < d < c3:
            slip[2] = -0.45                                            # front-left locks
        if lap == 4 and c3 + 20 < d < c3 + 60:
            slip[0] = slip[1] = 0.35                                   # rears spin up on exit
        surface = [0, 0, 0, 0]
        c5 = CORNERS[4][0] * length
        if lap == 6 and c5 + 30 < d < c5 + 70:
            surface[0] = surface[2] = 7                                # two wheels on the grass
        hot = 13 if lap in (10, 11, 12) else 0
        base = (92 if compound == MEDIUM else 88) + 0.45 * age
        inner = [base + 6 + hot, base + 5 + hot, base, base - 1]
        surf_t = [i + 6 + 4 * math.sin(t * 0.7 + k) for k, i in enumerate(inner)]
        brake_t += (brk * np.array([150, 150, 205, 205]) - (brake_t - 380) * 0.16) * dt
        pressures = [21.8 + 0.02 * (i - 90) for i in inner]

        frames = []
        # Lap data for every car
        recs = []
        for i in range(22):
            if i >= 20:
                recs.append(LAP.pack(*[0] * 10, 0.0, 0.0, 0.0, *[0] * 15, 0, 0, 0, 0.0, 0))
                continue
            pos = order.index(i) + 1
            g = gaps[i] if pos > 1 else 0.0
            if sc_on and pos > 1:
                g = 0.6
            in_pit = 0
            if i == 0:
                in_pit = int(pit_in or pit_out)
            elif i == 1 and ((lap == 7 and d > length - 270) or (lap == 8 and d < 130)):
                in_pit = 1
            elif i == 7 and ((lap == 6 and d > length - 120) or (lap == 7 and d < 260)):
                in_pit = 1
            car_stops = stops if i == 0 else mate_stops if i == 1 else rival_stops if i == 7 else (1 if lap > 8 else 0)
            status = 4 if (i == 15 and lap >= 9) else 2
            pos_out = pos if status == 2 else 20
            recs.append(LAP.pack(last_laps[i], int(lap_t * 1000), 0, 0, 0, 0, int(g * 1000) % 60000, int(g // 60), 0, 0,
                                 d if i == 0 else max(0.0, d - g * 70), (lap - 1) * length + d, 0.0, pos_out, lap,
                                 in_pit, car_stops, min(2, int(x * 3)), 0, 0, 0, 0, 0, 0, START_ORDER.index(i) + 1,
                                 4 if in_pit == 0 else 2, status, 0, 0, 0, 0, 0.0, 0))
        frames.append(packet(2, t, frame, b"".join(recs) + bytes([0, 255])))

        tel = TELEMETRY.pack(int(v), thr, 0.3 * math.sin(x * 40), brk, 0, max(1, min(8, int(v / 40))), int(6000 + v * 35),
                             int(v > 280 and lap > 2 and not sc_on), 50, 0, *[int(b) for b in brake_t],
                             *[int(s) for s in surf_t], *[int(i) for i in inner], 105, *pressures, *surface)
        frames.append(packet(6, t, frame, tel * 22 + bytes([0, 0, 0])))
        a = x * 2 * math.pi
        mot = MOTION.pack(math.cos(a) * 700, 1.0, math.sin(a) * 450, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0,
                          2.5 * math.sin(a * 5), -4.0 * brk + 1.2 * thr, 1.0, 0.0, 0.0, 0.0)
        frames.append(packet(0, t, frame, mot * 22))
        frames.append(packet(13, t, frame, bytes(64) + struct.pack("<4f", *slip) + bytes(244 - 80)))
        statuses = []
        fuel_laps = (fuel - (laps - lap + 1 - x) * 1.62) / 1.62
        ers = 4e6 * (0.55 + 0.35 * math.sin(t / 20))
        for i in range(22):
            comp_i = compound if i == 0 else (HARD if (i == 1 and mate_stops) or (i == 7 and rival_stops) or (i > 1 and lap > 8 and i != 7) else MEDIUM)
            age_i = age if i == 0 else max(0, lap - 1 - (7 if comp_i == HARD else 0))
            flag = 3 if (i == 0 and lap == 5 and 0.4 < x < 0.45) else 0
            statuses.append(STATUS.pack(0, 0, 1, 57, int(pit_in or pit_out), fuel, 110.0, fuel_laps, 13000, 4000, 8,
                                        1, 0, comp_i, comp_i, age_i, flag, 0.0, 0.0, ers, 1, 0.0, 0.0, 0.0, 0))
        frames.append(packet(7, t, frame, b"".join(statuses)))
        if frame % 2 == 0:
            dmg = DAMAGE.pack(*wear, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 25 if 10 <= lap < 12 else 0, 0, *[0] * 16)
            frames.append(packet(10, t, frame, dmg * 22))
        if frame % 10 == 0:
            body = bytearray(724)
            struct.pack_into("<BbbBHBbB", body, 0, 1, 34, 23, laps, int(length), 15, 7, 0)
            body[13] = 80
            body[16] = 255
            body[124] = 1 if sc_on else 0
            body[126] = 3
            for k, (minutes, w, rain) in enumerate(((0, 1, 5), (10, 2, 25), (15, 3, 45))):
                struct.pack_into("<BBBbbbbB", body, 127 + 8 * k, 15, minutes, w, 34, 0, 23, 0, rain)
            body[653], body[654] = 6, 9
            session_body = bytes(body)
            frames.append(packet(1, t, frame, session_body))
        if frame % 100 == 0:
            parts = b"".join(PARTICIPANT.pack(int(i != 0), i, 255, TEAM_OF[i], 0, 10 + i, 1, NAMES[i].encode(), 1, 1, 0, 1, 0, bytes(12))
                             for i in range(20)) + bytes(57 * 2)
            frames.append(packet(4, t, frame, bytes([20]) + parts))
        for (b_lap, b_at), bits in list(buttons.items()):
            if lap == b_lap and x >= b_at:
                events.append(packet(3, t, frame, b"BUTN" + struct.pack("<I", bits) + bytes(8)))
                del buttons[(b_lap, b_at)]
        frames += events
        events = []
        for f in frames:
            yield t, f

        # Move on
        t += dt
        frame += 1
        step = v / 3.6 * dt
        d += step
        lap_t += dt if d >= 0 else 0.0
        if d >= 0:
            wear += np.array(WEAR[compound]) * step / length
            fuel -= 1.62 * (1.02 + 0.05 * (lap / laps)) * step / length
        if lap == 5 and d > 0.5 * length and order.index(1) > order.index(0):
            i0, i1 = order.index(0), order.index(1)
            order[i0], order[i1] = 1, 0                                # the team swaps its cars
            gaps[0], gaps[1] = 0.6, 2.3
        if d >= length:
            over = (d - length) / (v / 3.6)                            # time since the car crossed the line
            lap_time = lap_t - over
            last_ms = int(lap_time * 1000)
            for i in range(20):
                pace = -0.35 if (i == 1 and 2 <= lap <= 5) else (0.1 * order.index(i) - 0.4 + rng.normal(0, 0.15))
                last_laps[i] = last_ms if i == 0 else int((lap_time + pace) * 1000)
            if best is None or lap_time < best:
                best = lap_time
                if lap > 1:
                    events.append(packet(3, t, frame, b"FTLP" + struct.pack("<Bf", 0, lap_time) + bytes(7)))
            if lap == 6:
                rival_stops = 1
            if lap == 7:
                compound, age, stops, wear = HARD, 0, 1, np.zeros(4)
                mate_stops = 1
            else:
                age += 1
            if lap == 8:
                events.append(packet(3, t, frame, b"RTMT" + bytes([15]) + bytes(11)))
            lap, d, lap_t = lap + 1, d - length, over
            early, loss = new_lap_mods()
    yield t, packet(3, t, frame, b"CHQF" + bytes(12))
    yield t + 1.0, packet(1, t + 1.0, frame + 1, session_body)    # the game keeps sending after the flag


def main() -> None:
    ap = argparse.ArgumentParser(description="Send a made-up race to PitWall AI's live engineer.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=20777)
    ap.add_argument("--laps", type=int, default=15)
    ap.add_argument("--speed", type=float, default=1.0, help="faster than real time, e.g. 8")
    ap.add_argument("--hz", type=int, default=20, help="frames per second, like the game's UDP send rate")
    args = ap.parse_args()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    start = time.monotonic()
    print(f"Sending a {args.laps}-lap race to {args.host}:{args.port} at {args.speed:g}x. Ctrl+C stops.")
    last_lap_print = None
    try:
        for t, pkt in race(laps=args.laps, hz=args.hz):
            wait = start + t / args.speed - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            sock.sendto(pkt, (args.host, args.port))
            minute = int(t // 60)
            if minute != last_lap_print:
                last_lap_print = minute
                print(f"  {minute} min of race time sent")
    except KeyboardInterrupt:
        pass
    print("Done.")


if __name__ == "__main__":
    main()
