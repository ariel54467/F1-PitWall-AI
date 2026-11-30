"""Record the static demo: ask the real API what the website would ask, and save the answers.

The demo build of the website (`npm run build:demo`) reads these files instead of calling a
server, so it can be hosted as plain files, e.g. on GitHub Pages. It covers the one-click demos
and the choices around them (keep the banner in frontend/src/App.tsx in step with this list):

* Driving coach and ERS: every qualifying session of YEAR, with every driver's fastest lap in
  the coach and the ERS plan of the session's fastest lap under both rule sets, in race and
  qualifying mode (the pages open on DEMO_QUALI);
* Tyre strategy: each circuit's pre-race plan with its default settings, live mode (lap slider
  and safety-car button) at LIVE_CIRCUITS and after loading the LIVE_RACES, and every completed
  race of YEAR in "Compare with a real race".

In the demo the pages grey out every choice that isn't saved; a link to one gets a "not in this
demo" message. Run from backend/ (uses the OpenF1 cache, or downloads what is missing; about
10 minutes when cached):

    python -m scripts.build_demo [--out ../frontend/demo]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import time
import urllib.parse
from pathlib import Path

os.environ.setdefault("PITWALL_WARM", "0")  # no background download of the latest weekend

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "frontend" / "demo"
YEAR = 2026
DEMO_QUALI = (YEAR, 9, "Q")          # same as DEMO_QUALI in frontend/src/lib/api.ts
LIVE_CIRCUITS = ("Sakhir", "Silverstone")   # Sakhir: the page's default; Silverstone: the demo race
LIVE_RACES = (9,)   # a loaded race sets its own pit loss, so live mode asks again with that
LIVE_START = {"compound": "MEDIUM", "used": ["MEDIUM"]}  # the page's live-mode defaults
PAGE_DEFAULTS = {"season": 2026, "max_stops": 3}


# ----------------------------------------------------------------- request keys
# Must match demoKey() in frontend/src/lib/api.ts: method, path with sorted query parameters,
# and the JSON body with sorted keys and numbers written the way JavaScript writes them.
def _js_number(v: int | float) -> str:
    if isinstance(v, int):
        return str(v)
    if v != v or v in (float("inf"), float("-inf")):
        return "null"
    if v.is_integer() and abs(v) < 1e21:
        return str(int(v))
    text = repr(v)
    if "e" in text:
        raise ValueError(f"{v!r}: exponent formatting differs between Python and JavaScript")
    return text


def canonical(v) -> str:
    if v is None or isinstance(v, bool):
        return json.dumps(v)
    if isinstance(v, (int, float)):
        return _js_number(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(canonical(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ",".join(f"{json.dumps(str(k), ensure_ascii=False)}:{canonical(v[k])}" for k in sorted(v)) + "}"
    raise TypeError(f"can't put {type(v).__name__} in a request key")


def canonical_path(path: str) -> str:
    base, sep, query = path.partition("?")
    if not sep:
        return path
    pairs = sorted(urllib.parse.parse_qsl(query, keep_blank_values=True), key=lambda kv: kv[0])
    return f"{base}?{urllib.parse.urlencode(pairs)}"


def demo_key(method: str, path: str, body=None) -> str:
    key = f"{method} {canonical_path(path)}"
    return key if body is None else f"{key} {canonical(body)}"


# ----------------------------------------------------------------- recorder
class Recorder:
    def __init__(self, client: TestClient, out: Path):
        self.client, self.out = client, out
        self.responses: dict[str, str | list] = {}
        self.bytes = 0
        self.skipped: list[str] = []

    def _save(self, key: str, status: int, content: bytes) -> None:
        name = hashlib.sha1(key.encode()).hexdigest()[:16] + ".json"
        (self.out / "r" / name).write_bytes(content)
        self.responses[key] = name if status == 200 else [name, status]
        self.bytes += len(content)

    def call(self, method: str, path: str, body=None):
        """The response's JSON (None if it failed). 4xx answers are saved too, so the demo shows
        the same message the real site would; 5xx (OpenF1 down, a bug) are left out."""
        key = demo_key(method, path, body)
        if key in self.responses:   # asked before (e.g. a race at a circuit's default settings)
            entry = self.responses[key]
            return json.loads((self.out / "r" / entry).read_bytes()) if isinstance(entry, str) else None
        r = self.client.get(path) if method == "GET" else self.client.post(path, json=body)
        if r.status_code >= 500:
            self.skipped.append(f"{key[:120]} -> {r.status_code} {r.text[:200]}")
            return None
        self._save(key, r.status_code, r.content)
        return r.json() if r.status_code == 200 else None

    def get(self, path: str):
        return self.call("GET", path)

    def post(self, path: str, body: dict):
        return self.call("POST", path, body)


def circuit_params(c: dict) -> dict:
    """What the tyre page puts in its form when this circuit is picked."""
    return {"circuit": c["name"], "season": PAGE_DEFAULTS["season"], "total_laps": c["total_laps"],
            "track_temp": c["track_temp"], "air_temp": c["air_temp"]}


def plan(rec: Recorder, p: dict, pit_loss=None, current=None) -> None:
    """The two requests behind "Recommend strategy" (live mode re-asks only for the strategy)."""
    rec.post("/tyres/strategy", {**p, "max_stops": PAGE_DEFAULTS["max_stops"], "pit_loss": pit_loss, "current": current})
    if current is None:
        rec.post("/tyres/degradation", {**p, "max_life": min(60, max(30, p["total_laps"]))})


def live(rec: Recorder, p: dict, pit_loss=None) -> None:
    """Live mode as the slider moves and the safety-car button toggles. The slider changes the
    lap and the tyre's age together, so from the defaults (lap 20 on a 20-lap-old medium) every
    position is "lap n, tyre n laps old"."""
    for lap in range(1, p["total_laps"]):
        for sc in (False, True):
            plan(rec, p, pit_loss, current={"laps_completed": lap, "compound": LIVE_START["compound"], "tyre_age": lap,
                                            "used_compounds": LIVE_START["used"], "sc_now": sc})


def record(rec: Recorder) -> None:
    year, rnd, ses = DEMO_QUALI
    for path in ("/health", "/metrics", "/ers/presets"):
        rec.get(path)
    meta = rec.get("/tyres/meta")
    events = rec.get(f"/sessions/events?year={YEAR}") or []
    rounds = [e["round"] for e in events if e["completed"]]
    for r in sorted(set(rounds) | {rnd}):   # each weekend's sessions, for the pickers
        rec.get(f"/sessions/{YEAR}/{r}")

    # Every qualifying session, the page's default one first. Driving coach: each driver's fastest
    # lap against the session's best (the page's default reference). ERS: the session's fastest
    # lap, both rule sets, both modes.
    for r in [rnd] + [x for x in rounds if x != rnd]:
        started = time.time()
        drivers = rec.get(f"/sessions/{year}/{r}/{ses}/drivers") or []
        for d in drivers:
            rec.get(f"/sessions/{year}/{r}/{ses}/laps?driver={d['driver']}")
            rec.post("/telemetry/compare", {"year": year, "round": r, "session": ses, "driver": d["driver"], "lap": None,
                                            "ref_driver": None, "ref_lap": None})
        for preset in ("2026", "2022-2025"):
            for mode in ("race", "quali"):
                rec.post("/ers/optimise", {"year": year, "round": r, "session": ses, "driver": None, "lap": None,
                                           "preset": preset, "mode": mode, "overrides": None})
        print(f"qualifying R{r}: {len(drivers)} drivers, {time.time() - started:.0f} s", flush=True)

    # Tyre strategy: each circuit as it opens, then live mode.
    circuits = {c["name"]: c for c in meta["circuits"]}
    print(f"tyres: {len(circuits)} circuits", flush=True)
    for c in circuits.values():
        plan(rec, circuit_params(c))
    for name in LIVE_CIRCUITS:
        print(f"live mode: {name}", flush=True)
        live(rec, circuit_params(circuits[name]))

    # Compare with a real race. Loading one fills the form with that race's settings (pit loss
    # included) and, if the circuit changed, re-plans with them.
    print(f"races: {len(rounds)}", flush=True)
    for r in rounds:
        race = rec.get(f"/tyres/race/{YEAR}/{r}")
        if race:
            q = race["params"]
            p = {k: q[k] for k in ("circuit", "season", "total_laps", "track_temp", "air_temp")}
            plan(rec, p, pit_loss=q["pit_loss"])
            if r in LIVE_RACES:
                print(f"live mode after loading race {r}", flush=True)
                live(rec, p, pit_loss=q["pit_loss"])

    # Upload page: the two CSV templates, as plain files.
    (rec.out / "files").mkdir(exist_ok=True)
    for kind in ("telemetry", "stints"):
        r = rec.client.get(f"/upload/template/{kind}")
        r.raise_for_status()
        (rec.out / "files" / f"template-{kind}.csv").write_bytes(r.content)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT, help="output folder (default: frontend/demo)")
    out = ap.parse_args().out.resolve()
    (out / "r").mkdir(parents=True, exist_ok=True)
    for old in (out / "r").glob("*.json"):  # only files this script writes
        old.unlink()
    with TestClient(app) as client:
        rec = Recorder(client, out)
        record(rec)
    manifest = {"version": 1, "created": dt.date.today().isoformat(), "responses": dict(sorted(rec.responses.items()))}
    (out / "index.json").write_text(json.dumps(manifest, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"saved {len(rec.responses)} responses, {rec.bytes / 1e6:.1f} MB, to {out}")
    for s in rec.skipped:
        print("  not saved:", s)
    return 1 if rec.skipped else 0


if __name__ == "__main__":
    sys.exit(main())
