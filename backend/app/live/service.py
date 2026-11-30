"""Listening to the game: the UDP socket, the recorder and the engineer, and their threads.

LiveSession is the recorder and the engineer fed one packet at a time, with no threads (tests use
it directly with sync=True). LiveService adds a UDP listener thread, which decodes packets and
runs the engineer's quick checks, and a worker thread for the heavy work (lap analysis and
strategy), so a long computation never makes the listener drop packets.
"""
from __future__ import annotations

import queue
import socket
import threading
import time
import traceback
from pathlib import Path

import numpy as np

from app.live.engineer import Engineer
from app.live.game import LiveRecorder
from scripts.record_game import DEFAULT_OUT

TRACE_STEP_M = 10.0


class LiveSession:
    def __init__(self, out: Path = DEFAULT_OUT, sync: bool = False):
        self.lock = threading.RLock()        # guards the recorder (the listener writes, the API reads)
        self.jobs: queue.Queue = queue.Queue()
        self.engineer = Engineer()
        self.recorder = LiveRecorder(out, on_event=self._on_event)
        self.sync = sync
        self.packets = 0
        self.last_packet: float | None = None

    def _on_event(self, ev: dict) -> None:
        if ev["type"] == "session":
            self.engineer.reset()             # cheap, and must happen before this session's first check
        else:
            self.jobs.put(ev)

    def feed(self, data: bytes) -> None:
        with self.lock:
            self.recorder.handle(data)
            self.packets += 1
            self.last_packet = time.monotonic()
            now = self.recorder.session_time
            due = now - self.engineer.last_tick >= 0.5 or now < self.engineer.last_tick
            snap = self._snapshot(events=True) if due else None
        if snap is not None:
            for job in self.engineer.tick(snap):
                self.jobs.put(job)
        if self.sync:
            self.process()

    def _snapshot(self, events: bool = False) -> dict:
        snap = self.recorder.snapshot()
        if events:
            snap["events"], self.recorder.events = self.recorder.events, []
        return snap

    def snapshot(self) -> dict:
        with self.lock:
            return self._snapshot()

    def ask(self, topic: str) -> dict:
        """The driver asks the engineer (see answers.py). Raises KeyError for an unknown topic."""
        return self.engineer.ask(topic, self.snapshot())

    def hear(self, text: str, source: str = "voice", alternatives: list[str] | None = None) -> dict:
        """The driver talks to the engineer (see talk.py)."""
        return self.engineer.hear(text, self.snapshot(), source, alternatives, snap_fn=self.snapshot)

    def process(self) -> None:
        """Run every queued job (the worker thread calls run() one at a time instead)."""
        while True:
            try:
                job = self.jobs.get_nowait()
            except queue.Empty:
                return
            self.run(job)

    def run(self, job: dict) -> None:
        try:
            if job["type"] == "lap":
                self.engineer.on_lap(job, self.snapshot)
            elif job["type"] == "strategy":
                self.engineer.update_strategy(self.snapshot(), reason=job.get("reason", "lap"))
        except Exception:   # one bad lap must not stop the engineer
            traceback.print_exc()

    # ------------------------------------------------------------------ views
    def live_delta(self, snap: dict) -> dict | None:
        """The current lap against your best at this point of the lap."""
        best = self.engineer.best_samples()
        car = snap.get("car") or {}
        d, t = car.get("lap_distance"), car.get("lap_time")
        if not best or d is None or t is None or d <= 0:
            return None
        lap, arr = best
        best_t = float(np.interp(d, arr[:, 0], arr[:, 1]))
        delta = t - best_t
        total = float(arr[-1, 1])
        return {"best_lap": lap, "best_time": total, "delta": round(delta, 3), "predicted": round(total + delta, 3)}

    def trace(self) -> dict:
        """The current lap and your best lap every 10 m: speed, throttle, brake and the live gap."""
        with self.lock:
            lap = self.recorder.lap
            cur = np.array([s[:9] if len(s) > 8 else (*s[:8], None) for s in (lap.samples if lap else [])],
                           dtype=float) if lap and lap.samples else np.zeros((0, 9))
            length = self.recorder.session.get("track_length") or None
        best = self.engineer.best_samples()
        out = {"length": length, "current": None, "best": None, "best_lap": best[0] if best else None}

        def thin(a: np.ndarray) -> dict:
            idx = np.unique((a[:, 0] // TRACE_STEP_M).astype(int), return_index=True)[1]
            a = a[idx]
            brake = a[:, 8] if a.shape[1] > 8 and not np.isnan(a[:, 8]).all() else a[:, 4] * 100
            return {"distance": np.round(a[:, 0], 1).tolist(), "time": np.round(a[:, 1], 3).tolist(),
                    "speed": np.round(a[:, 2], 1).tolist(), "throttle": np.round(a[:, 3], 1).tolist(),
                    "brake": np.round(np.nan_to_num(brake), 1).tolist()}

        if best is not None:
            out["best"] = thin(best[1].astype(float))
        if len(cur):
            c = thin(cur)
            if best is not None:
                b = best[1]
                c["delta"] = np.round(np.array(c["time"]) - np.interp(c["distance"], b[:, 0], b[:, 1]), 3).tolist()
            out["current"] = c
        return out


class LiveService:
    """The one listener of the server (started from the Live page, or POST /live/start)."""

    def __init__(self):
        self.session: LiveSession | None = None
        self.sock: socket.socket | None = None
        self.port: int | None = None
        self.error: str | None = None
        self.out: Path = DEFAULT_OUT
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self.started: float | None = None
        self._rate: tuple[float, int] = (time.monotonic(), 0)
        self._last_rate = 0.0
        self._control = threading.Lock()   # start/stop one at a time (a page may ask twice at once)

    @property
    def listening(self) -> bool:
        return self.sock is not None and any(t.is_alive() for t in self._threads)

    def start(self, port: int = 20777, out: Path | None = None) -> dict:
        with self._control:
            return self._start(port, out)

    def _start(self, port: int, out: Path | None) -> dict:
        if self.listening and port in (self.port, 0):
            return self.status()
        self._stop_threads()
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 21)   # room for bursts while busy
            sock.bind(("0.0.0.0", port))     # all interfaces: a console on the network can reach it too
        except OSError as exc:
            sock.close()
            self.error = (f"Can't listen on UDP port {port} ({exc}). Another telemetry app (or "
                          "scripts/record_game.py) may be using it: close it, or pick another port here and in the game.")
            raise RuntimeError(self.error) from exc
        sock.settimeout(0.5)
        self.sock, self.port, self.error = sock, sock.getsockname()[1], None
        self.out = out or self.out
        if self.session is None:
            self.session = LiveSession(self.out)
        self._stop.clear()
        self.started = time.monotonic()
        self._threads = [threading.Thread(target=self._listen, name="live-udp", daemon=True),
                         threading.Thread(target=self._work, name="live-engineer", daemon=True)]
        for t in self._threads:
            t.start()
        return self.status()

    def stop(self) -> dict:
        with self._control:
            return self._stop_threads()

    def _stop_threads(self) -> dict:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=2)
        self._threads = []
        if self.sock is not None:
            self.sock.close()
            self.sock = None
        return self.status()

    def _listen(self) -> None:
        sock, session = self.sock, self.session
        while not self._stop.is_set():
            try:
                data, _ = sock.recvfrom(4096)
            except (TimeoutError, socket.timeout):
                continue
            except OSError:
                break
            try:
                session.feed(data)
            except Exception:   # a malformed packet must not stop the listener
                traceback.print_exc()

    def _work(self) -> None:
        session = self.session
        while not self._stop.is_set():
            try:
                job = session.jobs.get(timeout=0.5)
            except queue.Empty:
                continue
            session.run(job)

    def status(self) -> dict:
        s = self.session
        last = s.last_packet if s else None
        now = time.monotonic()
        t0, n0 = self._rate
        packets = s.packets if s else 0
        if now - t0 >= 1.0:
            self._rate = (now, packets)
            rate = (packets - n0) / (now - t0)
            self._last_rate = rate
        return {"listening": self.listening, "port": self.port, "error": self.error, "packets": packets,
                "packets_per_s": round(self._last_rate),
                "seconds_since_packet": round(now - last, 1) if last else None,
                "receiving": bool(last and now - last < 2.0),
                "folder": str(s.recorder.folder) if s and s.recorder.folder else str(self.out)}


service = LiveService()
