"""The race engineer: the live game turned into calls on the radio.

Two kinds of work:
* on_lap / update_strategy (heavy, the worker thread): each finished lap is coached against your
  best lap, your tyre degradation is measured from your lap times (fuel-corrected with the game's
  real fuel load), the game's tyre wear sets how long each set can last, and in a race the pit
  strategy is re-optimised from where you are (tyres, laps, safety car).
* tick (light, about twice a second): flags and safety cars, the box call as the lap ends, tyre
  wear, damage, fuel, battery, weather, penalties, race events, gaps, and the team's calls (team
  orders, not stacking behind the teammate, covering undercuts, the championship as it stands).

Every message has a priority: "urgent" (act now), "advice" (worth doing) or "info". The Live
page can read the first two (or all) out loud.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque

import numpy as np
import pandas as pd
from fastapi import HTTPException

from app.api.tyres import measure_degradation, run_strategy, sc_pit_loss
from app.config import DRY_COMPOUNDS, FUEL_EFFECT_S_PER_KG
from app.data import features
from app.data.schemas import CurrentStateIn, StrategyRequest
from app.live import answers, coach, talk
from app.live.game import INFRINGEMENTS
from app.live.team import TeamSettings, championship, pit_calls, standings_line, team_calls
from app.services import tyre_model
from scripts.record_game import EXTRA_COLS

WEAR_LIMIT = 75.0         # % worn: where the strategy ends a stint (grip falls away past ~70-75% in the game)
WEAR_CALLS = ((50, "info"), (65, "advice"), (75, "urgent"))
MIN_STINT_SHARE = 0.14   # the model's minimum stint (8 laps) as a share of a typical 57-lap race
DEG_CLIP = (0.3, 5.0)     # shorter game races wear tyres faster than real ones, so allow a wider range
COACH_MIN_S = {"race": 0.15, "other": 0.06}   # corner loss worth a radio call
WHEEL_NAMES = {"FL": "front-left", "FR": "front-right", "RL": "rear-left", "RR": "rear-right"}
THERMAL_SAY = {   # short spoken versions of coach.thermal_calls
    "tyres_hot_rear": "Rears are overheating. Gentle on the throttle out of the slow corners.",
    "tyres_hot_front": "Fronts are overheating. Less steering lock.",
    "tyres_cold": "Tyres are cold. Push to bring them in.",
    "brakes_hot": "Brakes are hot. Lift and coast into the big stops.",
    "brakes_cold": "Brakes are cold.",
}
N_COLS = 8 + len(EXTRA_COLS)


def fmt_lap(t: float | None) -> str:
    if t is None or not math.isfinite(t):
        return "–"
    return f"{int(t // 60)}:{t % 60:06.3f}"


def say_lap(t: float) -> str:
    """A lap time the way a voice reads it well: '1 31.4'."""
    return f"{int(t // 60)} {t % 60:04.1f}"


def plural(compound: str) -> str:
    return compound.lower() + "s"


def _age(car: dict) -> str:
    age = car.get("tyre_age") or 0
    return "fresh" if age <= 1 else f"{age}-lap-old"


def _array(samples: list) -> np.ndarray:
    """A lap's samples as float32 (None -> NaN): ~1 MB a lap instead of ~6 MB of Python tuples."""
    width = N_COLS if samples and len(samples[0]) == N_COLS else 8
    return np.array([[np.nan if v is None else v for v in s[:width]] for s in samples], dtype=np.float32)


class Engineer:
    def __init__(self):
        self.lock = threading.RLock()
        self.plan_lock = threading.Lock()   # one re-plan at a time (the worker's, or one the driver asked for)
        self.messages: deque[dict] = deque(maxlen=400)
        self.next_id = 1
        self.team = TeamSettings()
        self.coaching = True                # corner tips on the radio (the driver can say "no coaching")
        self.ai = talk.AiEngineer()
        self.reset()

    def reset(self) -> None:
        with self.lock:
            self.laps: dict[int, dict] = {}
            self.arrays: dict[int, np.ndarray] = {}
            self.best: int | None = None
            self.ref = None                 # (lap, grid, groups, bounds) of the best lap
            self.segments: dict[tuple[int, int], list[float]] = {}
            self.ideal: float | None = None
            self.analyses: dict[tuple[int, int], dict] = {}
            self.strategy: dict | None = None
            self.call: dict | None = None
            self.said: dict[str, tuple[float, int | None]] = {}
            self.prev: dict = {}
            self.announced = False
            self.last_tick = -1e9
            self.buttons = 0                # wheel buttons held (the game's BUTN events)
            self.wants: dict = {}           # the driver's plan wishes (change_plan), until their next stop
        self.ai.reset()

    # ------------------------------------------------------------------ messages
    def say(self, kind: str, priority: str, text: str, say: str | None = None, lap: int | None = None,
            at: float | None = None, **extra) -> dict:
        if kind == "coach" and not self.coaching:
            priority = "info"           # still written down, no longer read out
        with self.lock:
            m = {"id": self.next_id, "kind": kind, "priority": priority, "text": text, "say": text if say is None else say,
                 "lap": lap, "at": at, "clock": time.strftime("%H:%M:%S"), **extra}
            self.next_id += 1
            self.messages.append(m)
            return m

    def _due(self, code: str, now: float, lap: int | None, every_s: float | None = None,
             every_laps: int | None = None) -> bool:
        """Whether a recurring call may be made again (and if so, marks it made)."""
        last = self.said.get(code)
        ok = last is None or (every_s is not None and now - last[0] >= every_s) or (
            every_laps is not None and lap is not None and last[1] is not None and lap - last[1] >= every_laps)
        if ok:
            self.said[code] = (now, lap)
        return ok

    def since(self, after: int) -> list[dict]:
        with self.lock:
            return [m for m in self.messages if m["id"] > after]

    # ------------------------------------------------------------------ the driver asks
    def ask(self, topic: str, snap: dict, **extra) -> dict:
        """Answer the driver (a button on the Live page, or a wheel button mapped to a UDP Action).
        Answers are "advice", so they're read out unless the voice is off. `extra` goes on the
        message (reply_to: the driver line it answers)."""
        lap = (snap.get("car") or {}).get("lap")
        if topic == "repeat":
            with self.lock:
                last = next((m for m in reversed(self.messages) if m["priority"] in ("urgent", "advice")
                             and m["kind"] not in ("answer", "radio")), None)
            if last is None:
                return self.say("answer", "advice", "Nothing to repeat: no calls yet.", lap=lap, topic=topic, **extra)
            return self.say("answer", "advice", last["text"], last["say"], lap=lap, topic=topic, **extra)
        if topic == "quiet":     # the page owns the voice: it switches to urgent calls only (or back) and says so
            return self.say("radio", "advice", "From the wheel: quiet please, or back to the full radio.", "", lap=lap,
                            voice="toggle", **extra)
        if topic == "talk":      # push to talk from the wheel: the page opens the microphone
            return self.say("radio", "advice", "From the wheel: talk.", "", lap=lap, voice="listen", **extra)
        if topic not in answers.ANSWERS:
            raise KeyError(f"Unknown question: {topic}")
        if not snap.get("car"):
            return self.say("answer", "advice", "No data from the game yet.", lap=lap, topic=topic, **extra)
        text, spoken = answers.ANSWERS[topic](self, snap)
        return self.say("answer", "advice", text, spoken, lap=lap, topic=topic, **extra)

    def hear(self, text: str, snap: dict, source: str = "voice", alternatives: list[str] | None = None,
             snap_fn=None) -> dict:
        """The driver said something on the radio (see talk.py): log it, and answer. snap_fn gives
        the race as it is now (for plan changes made after the AI has thought about it)."""
        lap = (snap.get("car") or {}).get("lap")
        heard = self.say("driver", "info", text, "", lap=lap, source=source)
        reply, by = talk.respond(self, snap, text, alternatives or [], source, heard["id"], snap_fn)
        return {"heard": heard, "reply": reply, "engineer": by}

    # ------------------------------------------------------------------ the driver's plan
    def change_plan(self, snap: dict, box_lap: int | None = None, not_before_lap: int | None = None,
                    compound: str | None = None, stops_left: int | None = None, timing: str | None = None,
                    reset: bool = False) -> tuple[str, bool]:
        """Re-plan with the driver's wishes; (the new plan in words, whether every wish could be met).
        The wishes stay until the driver's next stop (update_strategy keeps applying them)."""
        ctx, car = snap.get("context") or {}, snap.get("car") or {}
        lap, total = car.get("lap"), ctx.get("total_laps")
        if not ctx.get("is_race"):
            return "There's no pit plan outside a race.", False
        if not lap:
            return "No data from the game yet.", False
        problems = []
        with self.lock:
            w = self.wants
            if reset:
                w.clear()
            if box_lap is not None:
                if box_lap < lap or (total and box_lap >= total):
                    problems.append(f"Lap {box_lap} can't be the stop: it's lap {lap} of {total}.")
                else:
                    w["box_lap"] = box_lap
                    w.pop("timing", None)
                    w.pop("not_before", None)
                    if stops_left is None and w.get("stops_left") == 0:
                        w.pop("stops_left")
            if not_before_lap is not None:
                w["not_before"] = max(not_before_lap, lap + 1)
                if w.get("box_lap") and w["box_lap"] < w["not_before"]:
                    w.pop("box_lap")
            if compound:
                w["compound"] = compound.upper()
            if stops_left is not None:
                if 0 <= stops_left <= 3:
                    w["stops_left"] = stops_left
                    if stops_left == 0:
                        for k in ("box_lap", "timing", "not_before", "compound"):
                            w.pop(k, None)
                else:
                    problems.append(f"{stops_left} stops isn't a plan.")
            if timing in ("early", "late"):
                w["timing"] = timing
                w.pop("box_lap", None)
        self.update_strategy(snap, reason="driver")
        s = self.strategy or {}
        problems += s.get("driver_notes") or []
        text = " ".join([self._plan_line(), *problems, *(s.get("driver_warnings") or [])])
        return text.strip(), not problems

    def _plan_line(self) -> str:
        c, s = self.call, self.strategy or {}
        if not c:
            return f"No plan: {s.get('reason') or 'waiting for the strategy model.'}"
        comp = f" for {c['compound']}" if c.get("compound") else ""
        if c["kind"] == "box":
            return f"New plan: box this lap (lap {c['lap']}){comp}."
        if c["kind"] == "stay":
            return f"New plan: box on lap {c['lap']}{comp}, {c['laps_to_go']} lap{'' if c['laps_to_go'] == 1 else 's'} from now."
        return f"New plan: no more stops, to the flag on the {plural(c['compound'])}."

    def plan_spoken(self) -> str | None:
        """The current call, short, for the voice."""
        c = self.call
        if not c:
            return None
        comp = f" {plural(c['compound']).capitalize()}." if c.get("compound") else ""
        if c["kind"] == "box":
            return f"Box this lap.{comp}"
        if c["kind"] == "stay":
            return f"Box lap {c['lap']}.{comp}"
        return "No more stops. To the flag."

    def wants_text(self) -> str:
        w = dict(self.wants)
        parts = []
        if w.get("box_lap"):
            parts.append(f"box on lap {w['box_lap']}")
        if w.get("not_before"):
            parts.append(f"no stop before lap {w['not_before']}")
        if w.get("compound"):
            parts.append(f"{plural(w['compound'])} at the next stop")
        if w.get("stops_left") is not None:
            parts.append("no more stops" if w["stops_left"] == 0 else f"{w['stops_left']} more stop{'s' if w['stops_left'] > 1 else ''}")
        if w.get("timing"):
            parts.append("box early in the window" if w["timing"] == "early" else "go long in the window")
        return ", ".join(parts)

    def _manual_call(self, lap: int | None) -> dict | None:
        """The driver's own box call, for when the strategy model can't plan (wet tyres, its own error)."""
        w = self.wants
        if not w.get("box_lap") or not lap:
            return None
        b = max(w["box_lap"], lap)
        return {"kind": "box" if b <= lap else "stay", "lap": b, "compound": w.get("compound"), "laps_to_go": b - lap,
                "window": None, "driver": True}

    def _choose(self, res: dict, wear: dict) -> tuple[dict, list[str]]:
        """The model's best strategy that meets the driver's stop count and compound, with notes on
        any wish it can't meet (that wish is dropped)."""
        w, notes = self.wants, []
        cands = res["strategies"]
        if w.get("stops_left") is not None:
            pick = [s for s in cands if s["stops"] == w["stops_left"]]
            if pick:
                cands = pick
            else:
                n = w.pop("stops_left")
                why = (f" These tyres reach {WEAR_LIMIT:.0f}% wear in about {wear['laps_left']} laps."
                       if n == 0 and wear.get("laps_left") is not None else "")
                notes.append(("Can't make it to the flag without another stop." if n == 0 else f"No {n}-stop plan works from here.") + why)
        comp = w.get("compound")
        if comp in DRY_COMPOUNDS:
            pick = [s for s in cands if s["stops"] >= 1 and s["sequence"][1] == comp]
            if pick:
                cands = pick
            elif any(s["stops"] >= 1 for s in cands):
                w.pop("compound")
                notes.append(f"{plural(comp).capitalize()} don't fit a plan from here (the two-compound rule, or they wouldn't last).")
        return cands[0], notes

    # ------------------------------------------------------------------ laps
    def on_lap(self, ev: dict, snap_fn) -> None:
        """A lap is over: store it, coach it, and (in a race) re-plan the strategy."""
        arr = _array(ev["samples"]) if ev["samples"] else np.zeros((0, 8), np.float32)
        fuel = [f for f in (ev["fuel_start"], ev["fuel_end"]) if f is not None]
        rec = {k: ev[k] for k in ("lap", "time", "invalid", "pit", "complete", "green", "compound", "tyre_life",
                                  "neutralised", "position")}
        rec.update(fuel=round(sum(fuel) / len(fuel), 2) if fuel else None, wear_start=ev["wear_start"],
                   wear_end=ev["wear_end"], tip=None, events=[], thermal=None, delta=None)
        ctx = ev["context"]
        usable = ev["complete"] and not ev["pit"] and len(arr) > 100
        with self.lock:
            prior = self.best
            self.laps[rec["lap"]] = rec
            if usable:
                self.arrays[rec["lap"]] = arr
        race = bool(ctx.get("is_race"))
        lap_no, t = rec["lap"], rec["time"]
        if not usable:
            why = " (pit lap)" if ev["pit"] else " (only part of it was recorded)"
            self.say("lap", "info", f"Lap {lap_no}: {fmt_lap(t)}{why}.", lap=lap_no)
        else:
            self._coach(rec, arr, prior, race)
        if race:
            self.update_strategy(snap_fn(), reason="lap")

    def _better(self, a: dict, b: dict | None) -> bool:
        """Is lap a a better reference than lap b? Valid laps beat deleted ones, then the faster."""
        if b is None:
            return True
        return (not a["invalid"], -a["time"]) > (not b["invalid"], -b["time"])

    def _coach(self, rec: dict, arr: np.ndarray, prior: int | None, race: bool) -> None:
        lap_no, t = rec["lap"], rec["time"]
        best = self.laps.get(prior) if prior is not None else None
        analysis = None
        if best is not None and prior in self.arrays and not rec["neutralised"]:   # no coaching behind a safety car
            try:
                analysis = coach.compare_game_laps(arr, self.arrays[prior], f"Lap {lap_no} ({fmt_lap(t)})",
                                                   f"Lap {prior} ({fmt_lap(best['time'])}, your best)",
                                                   f"Lap {lap_no}", f"Lap {prior}")
            except (HTTPException, ValueError, IndexError, KeyError):
                analysis = None
        with self.lock:
            if self._better(rec, best) and not rec["neutralised"]:
                self.best, self.ref = lap_no, None
            if analysis:
                self.analyses[(lap_no, prior)] = analysis
                game = analysis.get("game") or {}
                rec["events"] = [{k: e.get(k) for k in ("kind", "corner", "detail")} for e in game.get("events", [])]
                rec["thermal"] = game.get("thermal")
                top = analysis["recommendations"][0] if analysis["recommendations"] else None
                rec["tip"] = top["headline"] if top else None
        new_best = self.best == lap_no

        # The lap time
        if best is None:
            self.say("lap", "info", f"Lap {lap_no}: {fmt_lap(t)}{' (deleted)' if rec['invalid'] else ''}. "
                     "That's the reference lap for now.", f"Lap time {say_lap(t)}.", lap=lap_no)
        elif rec["neutralised"]:
            self.say("lap", "info", f"Lap {lap_no}: {fmt_lap(t)} (safety car or VSC).", lap=lap_no)
            return
        elif rec["invalid"]:
            self.say("lap", "info", f"Lap {lap_no}: {fmt_lap(t)}, deleted for track limits.", "Lap deleted.", lap=lap_no)
        elif new_best and best["invalid"]:
            self.say("lap", "info", f"Lap {lap_no}: {fmt_lap(t)}. Your first clean lap: the new reference.",
                     f"Lap time {say_lap(t)}.", lap=lap_no)
        elif new_best:
            gain = best["time"] - t
            self.say("lap", "advice", f"Lap {lap_no}: {fmt_lap(t)}, a new best by {gain:.3f} s!",
                     f"New best. {say_lap(t)}. Up {gain:.1f}.", lap=lap_no)
        else:
            d = t - best["time"]
            self.say("lap", "info", f"Lap {lap_no}: {fmt_lap(t)}, {d:+.3f} s to your best.",
                     f"{say_lap(t)}. Plus {d:.1f}.", lap=lap_no)

        # Where the time went (only when it's a clear corner loss, so the radio isn't busy every lap)
        if analysis and analysis["recommendations"] and not new_best:
            top = analysis["recommendations"][0]
            if top["time_lost"] >= COACH_MIN_S["race" if race else "other"]:
                where = self._where(analysis, top["corner"])
                tip = top["causes"][0]["tip"] if top["causes"] else None
                text = f"{top['corner']}{where} cost {top['time_lost']:.2f} s against your best" + (f": {tip}." if tip else ".")
                spoken = f"{self._spoken_corner(top['corner'])}. {tip[0].upper()}{tip[1:]}." if tip else f"Lost time at {self._spoken_corner(top['corner'])}."
                self.say("coach", "advice", text[0].upper() + text[1:], spoken, lap=lap_no)
        if analysis:
            events = (analysis.get("game") or {}).get("events", [])
            groups: dict[str, list[str]] = {}
            for e in events:
                groups.setdefault(e["kind"], []).append(e.get("corner") or f"{e['distance'] / 1000:.1f} km")
            names = {"lockup": "Lock-up", "wheelspin": "Wheelspin", "off": "Off track"}
            for kind, where in groups.items():
                uniq = list(dict.fromkeys(where))
                self.say("coach", "advice" if kind != "wheelspin" else "info",
                         f"{names[kind]}{'s' if len(where) > 1 and kind == 'lockup' else ''} at {', '.join(uniq)} on lap {lap_no}.",
                         f"{names[kind]} at {self._spoken_corner(uniq[0])}.", lap=lap_no)
            for code, priority, text in coach.thermal_calls(rec["thermal"]):
                if self._due(code, lap_no, lap_no, every_laps=3):
                    self.say("car", priority, text, THERMAL_SAY.get(code), lap=lap_no)
        self._update_ideal(lap_no)

    @staticmethod
    def _where(analysis: dict, corner: str) -> str:
        m = next((m for m in analysis["markers"] if m["label"] == corner), None)
        return f" ({m['distance'] / 1000:.1f} km)" if m else ""

    @staticmethod
    def _spoken_corner(label: str) -> str:
        return ("Corner " + label[1:].split("-")[0]) if label.startswith("C") else label

    def _update_ideal(self, lap_no: int) -> None:
        """Your best corner segments added up: the lap you've shown you can do."""
        with self.lock:
            best = self.best
            if best is None or best not in self.arrays:
                return
            if self.ref is None or self.ref[0] != best:
                self.ref = (best, *coach.reference(self.arrays[best]))
            ref = self.ref
            laps = [n for n, r in self.laps.items() if n in self.arrays and not r["invalid"]]
        _, grid, groups, bounds = ref
        rows = []
        for n in laps:
            key = (n, best)
            if key not in self.segments:
                try:
                    self.segments[key] = coach.segment_times(self.arrays[n], grid, groups, bounds)
                except (ValueError, IndexError, KeyError):
                    continue
            rows.append(self.segments[key])
        if len(rows) < 2:
            return
        ideal = float(np.sum(np.min(np.array(rows), axis=0)))
        old, best_time = self.ideal, self.laps[best]["time"]
        self.ideal = ideal
        if best_time - ideal >= 0.2 and (old is None or old - ideal >= 0.1) and self._due("ideal", lap_no, lap_no, every_laps=3):
            self.say("coach", "info", f"Your best corners add up to {fmt_lap(ideal)}: {best_time - ideal:.2f} s still on "
                     "the table.", lap=lap_no)

    def lap_analysis(self, lap_no: int) -> dict:
        """This lap against your best (or, for the best lap itself, against your second best)."""
        with self.lock:
            if lap_no not in self.arrays:
                raise KeyError(f"Lap {lap_no} isn't a complete timed lap")
            ref = self.best if self.best != lap_no else None
            if ref is None:
                others = sorted((r for n, r in self.laps.items() if n in self.arrays and n != lap_no),
                                key=lambda r: (r["invalid"], r["time"]))
                ref = others[0]["lap"] if others else None
            if ref is None:
                raise KeyError("Only one timed lap so far: drive another to compare")
            cached = self.analyses.get((lap_no, ref))
            if cached:
                return cached
            user, best = self.arrays[lap_no], self.arrays[ref]
            ut, rt = self.laps[lap_no]["time"], self.laps[ref]["time"]
        label = "your best" if ref == self.best else "your next best"
        out = coach.compare_game_laps(user, best, f"Lap {lap_no} ({fmt_lap(ut)})",
                                      f"Lap {ref} ({fmt_lap(rt)}, {label})", f"Lap {lap_no}", f"Lap {ref}")
        with self.lock:
            self.analyses[(lap_no, ref)] = out
        return out

    # ------------------------------------------------------------------ strategy
    def _stints(self) -> pd.DataFrame:
        rows = sorted(self.laps.values(), key=lambda r: r["lap"])
        stint, prev, out = 0, None, []
        for r in rows:
            if prev is None or r["compound"] != prev["compound"] or (
                    r["tyre_life"] and prev["tyre_life"] and r["tyre_life"] < prev["tyre_life"]):
                stint += 1
            out.append({**r, "Stint": stint})
            prev = r
        return pd.DataFrame(out)

    def _wear_rates(self, df: pd.DataFrame) -> dict:
        """Tyre wear per lap of the worst wheel, per stint, from the game's wear readings."""
        rates = {}
        for stint, g in df.groupby("Stint"):
            g = g[g["wear_end"].notna()]
            if len(g) < 2:
                continue
            w = np.array([max(x) for x in g["wear_end"]])
            laps = g["lap"].to_numpy()
            if laps[-1] > laps[0] and w[-1] > w[0]:
                rates[int(stint)] = {"compound": g["compound"].iloc[0], "per_lap": float((w[-1] - w[0]) / (laps[-1] - laps[0]))}
        return rates

    def update_strategy(self, snap: dict, reason: str = "lap") -> None:
        """Re-plan the race from here (see the module docstring), with the driver's wishes."""
        with self.plan_lock:
            self._update_strategy(snap, reason)

    def _update_strategy(self, snap: dict, reason: str) -> None:
        ctx, car = snap.get("context") or {}, snap.get("car") or {}
        lap, total = car.get("lap"), ctx.get("total_laps")
        with self.lock:   # wishes for laps gone by are over
            w = self.wants
            if lap and w.get("box_lap") and w["box_lap"] < lap:
                w.pop("box_lap")
            if lap and w.get("not_before") and w["not_before"] <= lap:
                w.pop("not_before")
        out = {"status": "off", "reason": None, "updated_lap": lap, "updated_for": reason, "wants": dict(self.wants) or None,
               "driver_notes": [], "driver_warnings": []}

        def done(**kw):
            out.update(kw)
            with self.lock:
                self.strategy = out
                if out["status"] != "ok":
                    self.call = self._manual_call(lap) if ctx.get("is_race") else None
                    if self.call:
                        out["call"] = self.call
            return None

        if not ctx.get("is_race"):
            return done(reason="Strategy calls are for races. In practice and qualifying the engineer coaches your laps.")
        if not total or not lap:
            return done(reason="Waiting for the session details from the game.")
        if not 10 <= total <= 90:
            return done(reason=f"A {total}-lap race is outside the strategy model's range (10-90 laps).")
        if lap >= total:
            if self._due("final_lap", snap.get("session_time", 0), lap):
                self.say("strategy", "advice", "Final lap. Bring it home.", lap=lap)
            return done(reason="Final lap.")
        if car.get("in_pit"):
            return done(reason="In the pit lane: the plan updates as you rejoin.")
        compound = car.get("compound")
        if compound not in DRY_COMPOUNDS:
            return done(reason=f"On {str(compound).lower()} tyres: the strategy model covers dry tyres only.")
        try:
            tm = tyre_model()
        except HTTPException as exc:
            return done(status="error", reason=str(exc.detail))

        with self.lock:
            df = self._stints()
        season = int(min(2026, max(2023, ctx.get("season") or 2025)))
        circuit = ctx.get("circuit") or "Unknown"
        tt, at = float(ctx.get("track_temp") or 30), float(ctx.get("air_temp") or 22)

        # Your degradation, from green laps fuel-corrected with the fuel the game says was on board.
        deg_results, scale = [], None
        if len(df):
            g = df[df["green"] & ~df["pit"] & df["compound"].isin(DRY_COMPOUNDS) & df["tyre_life"].notna()].copy()
            if len(g) >= 4:
                fuel = g["fuel"].astype(float)
                if fuel.isna().any():   # no fuel readings: assume the usual even burn over the race
                    fuel = pd.Series(features.fuel_remaining_kg(g["lap"], total), index=g.index)
                g["FuelCorrected"] = g["time"] - FUEL_EFFECT_S_PER_KG * fuel
                g = g.rename(columns={"lap": "Lap", "compound": "Compound", "tyre_life": "TyreLife", "time": "LapTime"})
                g["TyreLife"] = g["TyreLife"].astype(int)
                deg_results, scale = measure_degradation(tm, g, circuit, season, tt, at, clip=DEG_CLIP)

        # How long the tyres can last, from the game's wear readings.
        rates = self._wear_rates(df) if len(df) else {}
        wear_now = max((car.get("tyre_wear") or {}).values(), default=None)
        cur_stint = int(df["Stint"].max()) if len(df) else None
        cur_rate = rates.get(cur_stint, {}).get("per_lap") if cur_stint and df["compound"].iloc[-1] == compound else None
        current_limit = None
        frac = min(1.0, (car.get("lap_distance") or 0) / (ctx.get("track_length") or 1))
        if cur_rate and wear_now is not None:
            end_of_lap = wear_now + cur_rate * (1 - frac)
            current_limit = max(0, int((WEAR_LIMIT - end_of_lap) // cur_rate))
        stint_limits = {}
        for r in rates.values():
            if r["compound"] in DRY_COMPOUNDS and r["per_lap"] > 0:
                stint_limits[r["compound"]] = min(stint_limits.get(r["compound"], 999), int(WEAR_LIMIT // r["per_lap"]))

        used = sorted({c for c in df["compound"]} & set(DRY_COMPOUNDS) | {compound}) if len(df) else [compound]
        sc_now = ctx.get("safety_car") in ("SC", "VSC")
        req = StrategyRequest(circuit=circuit, season=season, track_temp=tt, air_temp=at, total_laps=total,
                              deg_scale=scale or None,
                              current=CurrentStateIn(laps_completed=lap, compound=compound,
                                                     tyre_age=int(car.get("tyre_age") or 0) + 1,
                                                     used_compounds=used, sc_now=sc_now))
        # The model's shortest stint comes from full-length races: scale it to this race's length, and
        # near the end allow any length, so the two-compound rule can still be met.
        min_stint = int(np.clip(round(total * MIN_STINT_SHARE), 1, getattr(tm, "min_stint", 3)))
        try:
            limits = dict(stint_limits=stint_limits or None, current_limit=current_limit)
            limited = bool(stint_limits or current_limit is not None)
            res = None
            for ms, lim in ((min_stint, limits), (1, limits), (1, {})):
                if lim == {} and not limited and res is not None:
                    break
                res = run_strategy(tm, req, simulate=False, min_stint=ms, **lim)
                if res["strategies"]:
                    limited = limited and lim != {}
                    break
        except HTTPException as exc:
            return done(status="error", reason=str(exc.detail))
        if not res["strategies"]:
            return done(status="error", reason="No valid strategy from here.")

        with self.lock:
            best, notes = self._choose(res, {"laps_left": current_limit})
            w = dict(self.wants)
        warnings = []
        # The pit window is the model's best plan's: it applies while the driver keeps its number of stops.
        window = res["windows"][0] if res["windows"] and best["stops"] == res["strategies"][0]["stops"] else None
        if best["stops"] == 0:
            call = {"kind": "stay_to_flag", "compound": compound}
        else:
            pit = best["pit_laps"][0]
            if w.get("box_lap"):
                pit = w["box_lap"]
            elif w.get("timing") and window:
                target = window["earliest"] if w["timing"] == "early" else window["latest"]
                if target == pit:
                    warnings.append(f"Lap {pit} is already the {'earliest' if w['timing'] == 'early' else 'latest'} the window allows.")
                pit = target
            elif w.get("timing"):
                warnings.append("There's no pit window to move the stop in with this many stops.")
                with self.lock:
                    self.wants.pop("timing", None)
            if w.get("not_before"):
                pit = max(pit, w["not_before"])
            pit = min(max(pit, lap), total - 1)
            call = {"kind": "box" if pit <= lap else "stay", "lap": pit,
                    "compound": w["compound"] if w.get("compound") else best["sequence"][1],
                    "laps_to_go": pit - lap,
                    "window": [window["earliest"], window["latest"]] if window else None}
            curve = {p["lap"]: p["delta"] for p in (window or {}).get("curve", [])}
            call["stay_cost"] = curve.get(pit + 1)
            if w and current_limit is not None and pit - lap > current_limit:
                warnings.append(f"Careful: these tyres reach {WEAR_LIMIT:.0f}% wear in about {current_limit} laps, before lap {pit}.")
        if w:
            call["driver"] = True
        alts, seen = [], {best["stops"]}
        for s in res["strategies"][1:]:
            if s["stops"] not in seen:
                seen.add(s["stops"])
                alts.append(s)
        pit_loss = res["pit_loss"]
        out.update(status="ok", call=call, best=best, alternatives=alts[:2], windows=res["windows"],
                   recommendations=res["recommendations"], deg=deg_results, deg_scale=scale or None,
                   wear={"limit_pct": WEAR_LIMIT, "now_pct": wear_now, "per_lap": cur_rate,
                         "laps_left": current_limit, "stint_limits": stint_limits or None, "applied": limited},
                   pit_loss=pit_loss, sc_pit_loss=res.get("sc_pit_loss") or sc_pit_loss(tm, pit_loss),
                   circuit=circuit, circuit_known=res["circuit_known"], game_window=(snap.get("info") or {}).get("pit_window"),
                   total_laps=total, lap=lap, wants=dict(self.wants) or None, driver_notes=notes, driver_warnings=warnings)
        self._announce_call(call, out, lap, sc_now, reason, snap.get("session_time", 0))
        done()

    def _announce_call(self, call: dict, s: dict, lap: int, sc_now: bool, reason: str, now: float) -> None:
        prev = self.call
        with self.lock:
            self.call = call
        if reason == "driver":      # the driver asked for it: the reply to them says what the plan is now
            return
        comp = call.get("compound")
        sc_txt = f" The stop costs about {s['sc_pit_loss']:.0f} s under the safety car instead of {s['pit_loss']:.0f}." \
            if sc_now and s.get("sc_pit_loss") else ""
        if call["kind"] == "box":
            if not prev or prev.get("kind") != "box" or prev.get("compound") != comp or reason == "sc":
                self.say("strategy", "urgent", f"Box this lap for {comp}.{sc_txt}", f"Box this lap. {plural(comp).capitalize()}.", lap=lap)
            return
        if call["kind"] == "stay_to_flag":
            if not prev or prev.get("kind") != "stay_to_flag":
                self.say("strategy", "advice", f"Stay out to the flag on the {plural(comp)}.", lap=lap)
            return
        win = call.get("window")
        win_txt = f" (window laps {win[0]}–{win[1]})" if win else ""
        why = ""
        deg = s.get("deg") or []
        if deg and deg[-1].get("ratio"):
            r = deg[-1]["ratio"]
            if abs(r - 1) >= 0.2:
                why = f" Your {deg[-1]['compound'].lower()}s are degrading {abs(r - 1):.0%} {'faster' if r > 1 else 'slower'} than typical."
        wear = s.get("wear") or {}
        if wear.get("applied") and wear.get("laps_left") is not None and wear["laps_left"] <= call["laps_to_go"]:
            why += f" Tyre wear is the limit: {wear['now_pct']:.0f}% now, about {wear['per_lap']:.1f}% a lap."
        if not prev or prev.get("kind") not in ("stay", "box"):
            self.say("strategy", "advice", f"Plan: box on lap {call['lap']} for {comp}{win_txt}.{why}",
                     f"Plan is box lap {call['lap']}, {plural(comp)}.", lap=lap)
        elif prev.get("kind") == "stay" and (abs(prev["lap"] - call["lap"]) >= 2 or prev.get("compound") != comp):
            self.say("strategy", "advice", f"Plan change: box on lap {call['lap']} for {comp} (was lap {prev['lap']} for "
                     f"{prev['compound']}).{why}{sc_txt}", f"Plan change. Box lap {call['lap']}, {plural(comp)}.", lap=lap)
        elif call["laps_to_go"] == 2 and self._due(f"box_soon_{call['lap']}", now, lap):
            self.say("strategy", "info", f"Box in two laps, lap {call['lap']}, for {comp}{win_txt}.",
                     "Box in two laps.", lap=lap)

    # ------------------------------------------------------------------ the quick checks
    def tick(self, snap: dict) -> list[dict]:
        """Checks on the live state; returns jobs for the worker (a strategy re-plan)."""
        now = snap.get("session_time") or 0.0
        if now - self.last_tick < 0.5 and now >= self.last_tick:
            return []
        self.last_tick = now
        jobs: list[dict] = []
        ctx, car, info = snap.get("context") or {}, snap.get("car"), snap.get("info") or {}
        if not car or not ctx.get("track"):
            return jobs
        lap = car.get("lap")
        race = bool(ctx.get("is_race"))
        p = self.prev
        if not self.announced:
            self.announced = True
            self.say("session", "info", f"{ctx['session']} at {ctx['track']}"
                     + (f", {ctx['total_laps']} laps." if race and ctx.get("total_laps") else ".")
                     + " Radio check: the engineer is listening.", f"Radio check. {ctx['session']}, {ctx['track']}.", lap=lap)
            if race:
                jobs.append({"type": "strategy", "reason": "start"})

        # Safety car / VSC
        sc = ctx.get("safety_car")
        if "sc" in p and sc != p["sc"]:
            if sc == "SC":
                self.say("flag", "urgent", "Safety car! Safety car deployed.", "Safety car, safety car.", lap=lap, at=now)
            elif sc == "VSC":
                self.say("flag", "urgent", "Virtual safety car. Keep above the minimum delta.", "V S C, V S C.", lap=lap, at=now)
            elif sc is None and p["sc"] in ("SC", "VSC"):
                self.say("flag", "advice", "Track is green. Go, go, go!", lap=lap, at=now)
            if race and sc != "Formation lap":
                jobs.append({"type": "strategy", "reason": "sc"})
        p["sc"] = sc

        # FIA flags for your car
        flag = car.get("flag")
        if flag == 3 and self._due("yellow", now, lap, every_s=20):
            self.say("flag", "info", "Yellow flag. Careful, no overtaking.", "Yellow flag.", lap=lap, at=now)
        elif flag == 2 and race and self._due("blue", now, lap, every_s=30):
            self.say("flag", "advice", "Blue flags: let the faster car through.", "Blue flag.", lap=lap, at=now)

        # The box call as the lap ends
        call = self.call
        length = ctx.get("track_length") or 0
        if call and call.get("kind") == "box" and call.get("lap") == lap and length and not car.get("in_pit"):
            if (car.get("lap_distance") or 0) > 0.75 * length and self._due(f"boxbox_{lap}", now, lap):
                comp = call.get("compound")
                self.say("strategy", "urgent", f"Box, box. Box this lap{f' for {comp}' if comp else ''}.",
                         f"Box box. Box box.{f' {plural(comp).capitalize()}.' if comp else ''}", lap=lap, at=now)

        # Tyres: a new set out of the pit lane, and wear
        stint_key = (car.get("compound"), car.get("stops"))
        if p.get("in_pit") and not car.get("in_pit") and car.get("compound"):
            if car.get("stops", 0) > p.get("stops_in", 0):
                self.say("car", "info", f"New {plural(car['compound'])} fitted. Bring them up to temperature on the "
                         "out-lap.", lap=lap, at=now)
                with self.lock:
                    self.wants = {}     # the driver's wishes were for that stop
            if race:
                jobs.append({"type": "strategy", "reason": "pit"})   # re-plan on the new tyres
        if car.get("in_pit") and not p.get("in_pit"):
            p["stops_in"] = car.get("stops", 0)
        p["in_pit"] = car.get("in_pit")
        wear = car.get("tyre_wear") or {}
        if wear:
            wheel = max(wear, key=wear.get)
            for level, priority in WEAR_CALLS:
                if wear[wheel] >= level and self._due(f"wear_{level}_{stint_key}", now, lap):
                    tail = {50: "Halfway worn.", 65: "Grip will start to fall away.", 75: "They're finished: box soon."}[level]
                    self.say("car", priority, f"Tyre wear: {WHEEL_NAMES[wheel]} at {wear[wheel]:.0f}%. {tail}",
                             f"{WHEEL_NAMES[wheel]} at {wear[wheel]:.0f} percent.", lap=lap, at=now)

        # Damage
        wings = car.get("wings") or {}
        front = max(wings.get("front_left", 0), wings.get("front_right", 0))
        for level, priority, text in ((50, "urgent", "Heavy front wing damage ({v}%). Box for a new nose."),
                                      (20, "advice", "Front wing damage ({v}%). It will cost you downforce in the fast corners.")):
            if front >= level:
                if self._due(f"wing_{level}_{car.get('stops')}", now, lap):
                    self.say("car", priority, text.format(v=front),
                                 "Heavy wing damage. Box for a new nose." if level == 50 else f"Front wing damage, {front} percent.",
                                 lap=lap, at=now)
                break

        # Fuel and battery
        fl = car.get("fuel_laps")
        if race and fl is not None and (lap or 0) >= 3 and fl < -0.2 and self._due("fuel", now, lap, every_laps=2):
            self.say("car", "urgent" if fl < -0.8 else "advice",
                     f"Fuel is tight: {abs(fl):.1f} laps short on the MFD. Lift and coast into the big stops.",
                     "Fuel is tight. Lift and coast.", lap=lap, at=now)
        ers = car.get("ers_pct")
        if ers is not None and ers < 10 and (lap or 0) >= 2 and self._due("ers", now, lap, every_laps=3):
            self.say("car", "info", f"Battery is low ({ers:.0f}%). Let it recharge before the next attack.", lap=lap, at=now)

        # Weather
        code = ctx.get("weather_code")
        slicks = car.get("compound") in DRY_COMPOUNDS
        rain = next((f for f in info.get("forecast", []) if 0 < f["minutes"] <= 30 and (f["rain"] >= 40 or f["code"] >= 3)), None)
        if rain:
            key = f"rain_{rain['minutes']}_{rain['code']}"
            if p.get("rain") != key and self._due("rain", now, lap, every_s=180):
                self.say("weather", "advice", f"Rain expected in about {rain['minutes']} minutes ({rain['rain']}% chance, "
                         f"{rain['weather'].lower()}).", f"Rain expected in {rain['minutes']} minutes.", lap=lap, at=now)
            p["rain"] = key
        if code is not None and code >= 3 and slicks and self._due("wet_slicks", now, lap, every_laps=2):
            self.say("weather", "urgent", "It's raining and you're on slicks. Box for intermediates if it keeps up.",
                     "Rain. Think about inters.", lap=lap, at=now)

        # Penalties and warnings (lap data)
        for key, kind, priority, text in (("penalties_s", "penalty", "advice", "Time penalty: you now have {v} s to serve."),
                                          ("cc_warnings", "penalty", "info", "Track limits warning ({v}). Careful.")):
            v = car.get(key)
            if v is not None and key in p and v > p[key]:
                self.say(kind, priority, text.format(v=v), lap=lap, at=now)
            p[key] = v

        # Race events, and the driver's wheel buttons
        cars = snap.get("cars") or []
        by_index = {c["index"]: c for c in cars}
        player, mate_i = snap.get("player"), snap.get("teammate")
        for ev in snap.get("events") or []:
            if ev["code"] == "BUTN":
                for action in answers.pressed_actions(self.buttons, ev["buttons"]):
                    if action <= len(answers.WHEEL):
                        self.ask(answers.WHEEL[action - 1], snap)
                self.buttons = ev["buttons"]
            else:
                self._event(ev, by_index, player, mate_i, lap, now, race, cars)

        # Racing: position, gaps, the teammate and title rivals
        me = by_index.get(player)
        mate = by_index.get(mate_i) if mate_i is not None else None
        if race and me and (lap or 0) >= 1:
            pos = me["position"]
            if p.get("pos") and pos != p["pos"] and (lap or 0) >= 2 and self._due("pos", now, lap, every_s=8):
                up = pos < p["pos"]
                self.say("race", "info", f"{'Up' if up else 'Down'} to P{pos}.", f"P{pos}.", lap=lap, at=now)
            p["pos"] = pos
            by_pos = {c["position"]: c for c in cars}
            ahead, behind = by_pos.get(pos - 1), by_pos.get(pos + 1)
            if behind and behind is not mate and (behind.get("gap_ahead") or 99) < 1.0 and sc is None \
                    and self._due(f"drs_behind_{behind['index']}", now, lap, every_laps=3):
                tyres = f" on {_age(behind)} {plural(behind['compound'])}" if behind.get("compound") in DRY_COMPOUNDS else ""
                self.say("race", "info", f"{behind['name']} is {behind['gap_ahead']:.1f} s behind{tyres}, in DRS range.",
                         lap=lap, at=now)
            if ahead and ahead is not mate and (me.get("gap_ahead") or 99) < 1.0 and sc is None \
                    and self._due(f"drs_ahead_{ahead['index']}", now, lap, every_laps=3):
                tyres = f" They're on {_age(ahead)} {plural(ahead['compound'])}." if ahead.get("compound") in DRY_COMPOUNDS else ""
                self.say("race", "info", f"{me['gap_ahead']:.1f} s to {ahead['name']}: DRS range.{tyres}", lap=lap, at=now)

            # The teammate's stops
            if mate:
                if "mate_stops" in p and mate["stops"] > p["mate_stops"]:
                    p["mate_pitted"] = True
                if p.get("mate_pitted") and not mate["in_pit"]:
                    comp = mate.get("compound")
                    self.say("team", "info", f"{mate['name']} has pitted" + (f": now on {plural(comp)}." if comp else "."),
                             lap=lap, at=now)
                    p["mate_pitted"] = False
                p["mate_stops"] = mate["stops"]

            if self.team.priority != "off" and sc is None and (lap or 0) >= 2:
                laps_left = (ctx.get("total_laps") or 0) - (lap or 0)
                for c in team_calls(cars, me, mate, self.team, laps_left):
                    if self._due(f"team_{c['code']}", now, lap, every_laps=3):
                        self.say("team", c["priority"], c["text"], c["say"], lap=lap, at=now)
            strat = self.strategy or {}
            window = None
            if strat.get("status") == "ok" and strat.get("windows"):
                w = strat["windows"][0]
                window = {"earliest": w["earliest"], "latest": w["latest"]}
            box_now = bool(call and call.get("kind") == "box" and call.get("lap") == lap)
            for c in pit_calls(me, mate, behind, window, box_now, lap, (call or {}).get("stay_cost")):
                if self._due(f"pit_{c['code']}_{lap}", now, lap):
                    self.say("team" if c["code"] == "stack" else "strategy", c["priority"], c["text"], c["say"], lap=lap, at=now)

            # The championship as it stands
            if self.team.priority != "off" and (lap or 0) >= 2:
                total = ctx.get("total_laps") or 0
                final = lap == total and "standings_final" not in self.said
                if final or self._due("standings", now, lap, every_laps=5):
                    self.said["standings"] = (now, lap)
                    if final:
                        self.said["standings_final"] = (now, lap)
                    c = championship(cars, me, mate, self.team)
                    self.say("team", "info", standings_line(c, mate["name"] if mate else None, self.team), lap=lap, at=now)
        return jobs

    def _event(self, ev: dict, by_index: dict, player, mate_i, lap, now, race, cars) -> None:
        code = ev["code"]
        who = by_index.get(ev.get("car"))
        name = who["name"] if who else "A car"
        if code == "FTLP" and race:
            if ev["car"] == player:
                self.say("race", "advice", f"Fastest lap of the race: {fmt_lap(ev['time'])}!", "Fastest lap. Great job.",
                         lap=lap, at=now)
            elif self._due("ftlp", now, lap, every_laps=2):
                self.say("race", "info", f"{name} set the fastest lap: {fmt_lap(ev['time'])}.", lap=lap, at=now)
        elif code == "RTMT" and ev.get("car") != player:
            rival = (self.team.rival_driver or "").lower() == (name or "").lower()
            if ev.get("car") == mate_i:
                self.say("team", "advice", f"{name}, your teammate, has retired. It's on you for the team's points now.",
                         lap=lap, at=now)
            else:
                self.say("race", "advice" if rival else "info", f"{name} has retired."
                         + (" That's your title rival!" if rival else ""), lap=lap, at=now)
        elif code == "PENA" and ev.get("car") == player:
            why = INFRINGEMENTS.get(ev.get("infringement"), "an infringement")
            kind = ev.get("type")
            if kind == 4:
                self.say("penalty", "advice", f"{ev['time']} s time penalty for {why}.", f"{ev['time']} second penalty.",
                         lap=lap, at=now)
            elif kind in (0, 1):
                what = "Drive-through" if kind == 0 else "Stop-go"
                self.say("penalty", "urgent", f"{what} penalty for {why}. Serve it within three laps.",
                         f"{what} penalty.", lap=lap, at=now)
            elif kind == 5:
                self.say("penalty", "info", f"Warning for {why}.", lap=lap, at=now)
        elif code == "CHQF":
            me = by_index.get(player)
            mate = by_index.get(mate_i) if mate_i is not None else None
            if me and race:
                c = championship(cars, me, mate, self.team)
                self.say("race", "advice", f"Chequered flag! P{me['position']}. " + standings_line(
                    c, mate["name"] if mate else None, self.team), f"Chequered flag. P{me['position']}. Great job.",
                    lap=lap, at=now)

    # ------------------------------------------------------------------ views
    def laps_view(self) -> list[dict]:
        with self.lock:
            best = self.laps.get(self.best) if self.best is not None else None
            out = []
            for n in sorted(self.laps):
                r = self.laps[n]
                worn = max(r["wear_end"]) if r.get("wear_end") else None
                out.append({k: r[k] for k in ("lap", "time", "invalid", "pit", "complete", "green", "compound",
                                              "tyre_life", "neutralised", "position", "fuel", "tip", "events", "thermal")}
                           | {"delta": round(r["time"] - best["time"], 3) if best and r["complete"] and not r["pit"] else None,
                              "is_best": n == self.best, "wear": round(worn, 1) if worn is not None else None,
                              "analysable": n in self.arrays})
            return out

    def best_samples(self) -> tuple[int, np.ndarray] | None:
        with self.lock:
            if self.best is None or self.best not in self.arrays:
                return None
            return self.best, self.arrays[self.best]

