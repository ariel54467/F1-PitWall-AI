"""Talking to the engineer: what the driver says on the radio, and what the engineer says back.

The Live page turns the driver's voice into text (the browser's speech recognition) and posts it to
/live/say. Two engineers can answer:

* The AI engineer, when an Anthropic API key is set: Claude, given the race as the pit wall sees
  it with every line the driver says (race_brief: the plan, gaps, tyres, pace, fuel, weather, the
  team picture, the running order and the calls made since the driver last spoke). It keeps the
  conversation for the session, so "and the car behind?" follows on from the last question, and it
  can change the pit plan and the radio itself (TOOLS).
* The basic engineer, without a key or when the AI can't be reached: understand() picks out the
  usual questions and plan changes ("box this lap", "softs next", "can we go to the end", "gap
  behind?", "quiet please") and answers them from the same data.

Either way the reply goes out on the radio as an "answer", so the page's voice reads it.

Settings (environment variables): ANTHROPIC_API_KEY; PITWALL_AI_MODEL (default claude-opus-5-5;
claude-haiku-5-5 answers faster and costs far less); PITWALL_AI_EFFORT (default low: quick
replies); PITWALL_AI=off to keep to the basic engineer.

The conversation is append-only (earlier turns are never edited), which keeps the prompt cache
warm and the model's earlier thinking valid; after MAX_TURNS exchanges it starts again, carrying
the last few lines over as text.
"""
from __future__ import annotations

import os
import re
import threading
import traceback
from pathlib import Path
from typing import Callable

from app.live import answers

MODEL = os.environ.get("PITWALL_AI_MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("PITWALL_AI_EFFORT", "low")
MAX_TOKENS = 16000       # a ceiling, not a target: replies are a sentence or two
TIMEOUT_S = 30.0
MAX_STEPS = 3            # model calls for one driver line (a tool call and the reply after it)
MAX_TURNS = 40           # exchanges before the conversation starts again
SILENT = "[silent]"      # the AI's reply when an open-mic line wasn't for it
ALL_COMPOUNDS = ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET")
RADIO_MODES = {"urgent_only": "urgent", "key_calls": "key", "everything": "all"}
RADIO_TEXT = {"urgent": "urgent calls only", "key": "the key calls", "all": "every call"}
PROFILES = Path.home() / ".config" / "anthropic"   # `ant auth login` keeps its credentials here (the SDK reads them)

SYSTEM = """You are the race engineer on the pit wall for the driver of a car in the EA SPORTS F1 game, talking on the team radio during the session. The driver speaks to you; their words reach you through speech recognition, so expect mistakes ("books" for "box", missing or misheard words) and read them in the context of the race.

Every driver line comes with <race_state>: the race as the pit wall sees it right now, from the game's telemetry and the team's strategy model, plus the calls made on the radio since the driver last spoke. It is your only source of facts. Never invent a gap, lap time, lap number, position or tyre figure; if something isn't in it, say you don't have it.

How to talk:
- Like a real Formula 1 race engineer: calm, direct, a little warm. The driver is racing, so keep it short: usually one or two short sentences, about 30 words at most. Answer the question first.
- Your words are read out by a text-to-speech voice and shown on a screen. Write plain spoken sentences: no lists, markdown, emoji or symbols. Say "seconds", "percent", "degrees". Gaps to one decimal ("1.4 seconds"); lap times as "1 31.4".
- Use the names the race state gives. Know who the teammate is.
- Talk about whatever the driver brings up: the race, their driving, the car, the championship, how they feel. After a mistake, keep them calm and looking forward. If they vent or swear, stay calm and brief.
- When a line is marked (open mic) and isn't meant for you (the driver talking to themselves, an exclamation, a curse), reply with exactly [silent].

What you can change, with your tools:
- change_plan changes the pit plan. Use it when the driver decides or asks for a change ("box this lap", "let's go to the end", "softs next", "stay out", "go long", "back to the plan"), not when they only ask a question ("should we box?": answer with the plan and why). If what they want is a bad idea, say so briefly, and do it if they insist: it's their race. Wait for the tool's result, then confirm the new plan in a few words ("Copy. Box this lap, softs.").
- set_radio changes how much you say unprompted ("quiet please", "less talk", "talk to me", "no coaching"). Confirm in a word or two.
You can't control other cars, the game or the car's setup. Team orders you give are instructions to your own driver (let your teammate through, hold position, defend)."""


def _nullable(schema: dict) -> dict:
    return {"anyOf": [schema, {"type": "null"}]}


TOOLS = [
    {
        "name": "change_plan",
        "description": (
            "Change the pit plan the way the driver wants. Leave the fields you don't need as null. The team's "
            "strategy model re-plans around the wish and returns the new plan, or why part of the wish can't be "
            "done (it plans dry tyres only; with INTERMEDIATE or WET give box_lap). The driver's wishes stay in "
            "effect until their next stop, or until reset."),
        "strict": True,
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "box_lap": _nullable({"type": "integer", "description": "Box on this lap. The current lap means box this lap."}),
                "not_before_lap": _nullable({"type": "integer", "description": "Don't box before this lap (\"stay out\" means the next lap)."}),
                "compound": _nullable({"type": "string", "enum": list(ALL_COMPOUNDS), "description": "The tyres to fit at the next stop."}),
                "stops_left": _nullable({"type": "integer", "description": "Stops left in the race; 0 means no more stops, to the flag."}),
                "timing": _nullable({"type": "string", "enum": ["early", "late"],
                                     "description": "Box at the early end of the pit window (undercut) or the late end (go long)."}),
                "reset": {"type": "boolean", "description": "Forget the driver's wishes and go back to the model's own plan."},
            },
            "required": ["box_lap", "not_before_lap", "compound", "stops_left", "timing", "reset"],
        },
    },
    {
        "name": "set_radio",
        "description": "Change how much the engineer says on the radio unprompted. Answers to the driver are always spoken. Leave a field null to keep it.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "radio": _nullable({"type": "string", "enum": list(RADIO_MODES),
                                    "description": "urgent_only: box calls, safety cars, damage, penalties. key_calls: the usual (strategy, team orders, coaching). everything: lap times and all."}),
                "coaching": _nullable({"type": "boolean", "description": "Corner-by-corner driving tips after each lap on (true) or off (false)."}),
            },
            "required": ["radio", "coaching"],
        },
    },
]


# ---------------------------------------------------------------- the race, as the AI is told it
def _lap_line(r: dict) -> str:
    t = answers._lap(r["time"])
    flags = [w for w, on in (("deleted", r.get("invalid")), ("pit lap", r.get("pit")),
                             ("safety car", r.get("neutralised"))) if on]
    return f"lap {r['lap']} {t}" + (f" ({', '.join(flags)})" if flags else "")


def race_brief(eng, snap: dict, since: int) -> str:
    """Everything the pit wall knows right now, as text (see the module docstring)."""
    ctx, car, info = snap.get("context") or {}, snap.get("car"), snap.get("info") or {}
    if not car or not ctx.get("track"):
        return "<race_state>\nNo data from the game yet: the driver isn't on track, or the game isn't sending telemetry.\n</race_state>"
    race = bool(ctx.get("is_race"))
    lap, total = car.get("lap"), ctx.get("total_laps")
    out = [f"Session: {ctx.get('session')} at {ctx.get('track')}, lap {lap}" + (f" of {total}" if race and total else "") + "."]
    if ctx.get("safety_car"):
        out.append(f"{ctx['safety_car']} out.")
    if car.get("in_pit"):
        out.append("The driver is in the pit lane.")
    sections = [("Plan", answers.plan)] if race else []
    sections += [("Gaps", answers.gaps), ("Tyres and brakes", answers.tyres), ("Pace", answers.pace),
                 ("Fuel and battery", answers.fuel), ("Weather", answers.weather), ("Team", answers.team)]
    for title, fn in sections:
        try:
            out.append(f"{title}: {fn(eng, snap)[0]}")
        except Exception:   # a missing channel mustn't stop the conversation
            continue
    wishes = eng.wants_text()
    if race:
        out.append(f"The driver's own plan wishes in effect: {wishes}." if wishes else "The plan is the strategy model's own (no driver wishes).")
    damage = [f"{k.replace('_', ' ')} wing {v}%" for k, v in (car.get("wings") or {}).items() if v]
    torn = [f"{w} {v:.0f}%" for w, v in (car.get("tyre_damage") or {}).items() if v and v >= 5]
    if torn:
        damage.append(f"tyre damage {', '.join(torn)}")
    if damage:
        out.append("Damage: " + ", ".join(damage) + ".")
    if car.get("penalties_s"):
        out.append(f"Time penalties: {car['penalties_s']} s.")
    if car.get("cc_warnings"):
        out.append(f"Track limits warnings: {car['cc_warnings']}.")
    with eng.lock:
        laps = [eng.laps[n] for n in sorted(eng.laps)][-4:]
        tip = next((r["tip"] for r in reversed(laps) if r.get("tip")), None)
    if laps:
        out.append("Recent laps: " + "; ".join(_lap_line(r) for r in laps) + ".")
    if tip:
        out.append(f"Where the last coached lap lost the most time against the best: {tip}")
    out.append(f"Corner coaching on the radio: {'on' if eng.coaching else 'off (the driver asked)'}.")
    if race:
        cars = sorted((c for c in snap.get("cars") or [] if c.get("position")), key=lambda c: c["position"])
        me, mate = snap.get("player"), snap.get("teammate")
        order = []
        for c in cars:
            who = c["name"] + (" (YOU)" if c["index"] == me else " (teammate)" if c["index"] == mate else "")
            bits = [f"P{c['position']} {who}"]
            if c.get("gap_ahead") is not None and c["position"] > 1:
                bits.append(f"+{c['gap_ahead']:.1f}")
            if c.get("compound"):
                bits.append(f"{c['compound'][0]}{c.get('tyre_age') or 0}")
            if c.get("stops"):
                bits.append(f"{c['stops']} stop{'s' if c['stops'] > 1 else ''}")
            if c.get("in_pit"):
                bits.append("in pits")
            if c.get("retired"):
                bits.append("out")
            order.append(" ".join(bits))
        if order:
            out.append("Running order (gap to the car ahead in seconds, tyre letter and age in laps): " + "; ".join(order) + ".")
    said = [m for m in eng.since(since) if m["kind"] not in ("driver", "radio") and m["text"]
            and not (m["kind"] == "answer" and m.get("topic") == "chat")]
    if said:
        lines = [f"- lap {m['lap']}: {m['text']}" + (" (the driver asked with a button)" if m["kind"] == "answer" else "")
                 for m in said[-12:]]
        out.append("On the radio since the driver last spoke to you:\n" + "\n".join(lines))
    return "<race_state>\n" + "\n".join(out) + "\n</race_state>"


# ---------------------------------------------------------------- the AI engineer
def _ai_wanted() -> tuple[bool, str | None]:
    if os.environ.get("PITWALL_AI", "").strip().lower() in ("off", "0", "false", "no"):
        return False, "The AI engineer is switched off (PITWALL_AI=off)."
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_PROFILE") \
            or PROFILES.is_dir():
        return True, None
    return False, "No Anthropic API key: set ANTHROPIC_API_KEY and restart the server for the AI engineer."


class AiEngineer:
    def __init__(self):
        self.lock = threading.Lock()
        self.client = None
        self.off_reason: str | None = None     # set when the API turned the key down: off until a restart
        self.error: str | None = None          # the last failure (the basic engineer answered instead)
        self.reset()

    def reset(self) -> None:
        """A new session: a new conversation."""
        with self.lock:
            self.history: list[dict] = []
            self.pending: list[dict] = []          # tool results to send with the driver's next line
            self.log: list[tuple[str, str]] = []   # (driver, engineer) lines, carried over when it starts again
            self.carry: str | None = None
            self.seen = 0                          # the last radio message the AI has been told about

    def status(self) -> dict:
        wanted, why = _ai_wanted()
        on = wanted and self.off_reason is None
        return {"ai": on, "model": MODEL if on else None, "why_not": None if on else (self.off_reason or why),
                "error": self.error}

    def _client(self):
        wanted, _ = _ai_wanted()
        if not wanted or self.off_reason:
            return None
        if self.client is None:
            try:
                import anthropic
            except ImportError:
                self.off_reason = "The anthropic package isn't installed: pip install -r requirements.txt, then restart."
                return None
            self.client = anthropic.Anthropic(timeout=TIMEOUT_S, max_retries=1)
        return self.client

    def _create(self, client):
        return client.beta.messages.create(
            model=MODEL, max_tokens=MAX_TOKENS, system=SYSTEM, tools=TOOLS, messages=self.history,
            output_config={"effort": EFFORT},
            cache_control={"type": "ephemeral"},               # the conversation so far is read from the cache
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",   # a declined request is retried on another model
        )

    def reply(self, eng, snap: dict, line: str, source: str, run_tool: Callable[[str, dict], tuple[str, bool]]) -> str | None:
        """The AI engineer's answer to one driver line: the reply text, SILENT, or None when the AI
        isn't available or declined (the basic engineer answers). API errors are raised."""
        client = self._client()
        if client is None:
            return None
        import anthropic
        with self.lock:
            if len(self.log) >= MAX_TURNS:
                recent = self.log[-6:]
                self.history, self.pending, self.log = [], [], []
                self.carry = "Earlier on the radio this session:\n" + "\n".join(f'Driver: "{d}" / You: "{e}"' for d, e in recent)
            blocks = [*self.pending]
            if self.carry:
                blocks.append({"type": "text", "text": self.carry})
            blocks.append({"type": "text", "text": race_brief(eng, snap, self.seen)})
            blocks.append({"type": "text", "text": f'Driver{" (open mic)" if source == "open_mic" else ""}: "{line}"'})
            self.history.append({"role": "user", "content": blocks})
            self.pending, self.carry = [], None
            self.seen = eng.next_id - 1
            text = ""
            try:
                for step in range(MAX_STEPS):
                    resp = self._create(client)
                    self.history.append({"role": "assistant", "content": resp.content})
                    if resp.stop_reason == "refusal":
                        return None
                    said = " ".join(b.text.strip() for b in resp.content if b.type == "text" and b.text.strip())
                    text = said or text
                    uses = [b for b in resp.content if b.type == "tool_use"]
                    if not uses:
                        break
                    results = []
                    for u in uses:
                        out, ok = run_tool(u.name, u.input)
                        results.append({"type": "tool_result", "tool_use_id": u.id, "content": out} | ({} if ok else {"is_error": True}))
                    if step == MAX_STEPS - 1:
                        self.pending = results      # sent with the next line, so the history stays well formed
                    else:
                        self.history.append({"role": "user", "content": results})
            except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:
                self.off_reason = f"The Anthropic API turned the key down ({exc.status_code}): check ANTHROPIC_API_KEY, then restart."
                raise
            self.error = None
            self.log.append((line, text))
            return text


# ---------------------------------------------------------------- the basic engineer
UNITS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9}
TEENS = {"ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
         "seventeen": 17, "eighteen": 18, "nineteen": 19}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
MISHEARD = {"books": "box", "bucks": "box", "bocks": "box", "boks": "box", "fox": "box", "boxes": "box", "pitt": "pit",
            "tires": "tyres", "tire": "tyre", "mediums": "medium", "softs": "soft", "hards": "hard", "inters": "inter",
            "intermediates": "inter", "intermediate": "inter", "wets": "wet"}
COMPOUND_WORDS = {"soft": "SOFT", "medium": "MEDIUM", "hard": "HARD", "inter": "INTERMEDIATE", "wet": "WET"}
QUESTION = re.compile(r"^(what|whats|when|whens|where|wheres|who|whos|how|hows|why|should|shall|do|does|did|is|are|am|"
                      r"can|could|will|would|any|have|has|which)\b")
BOX = re.compile(r"\b(box|boxing|pit|pitting|come in|coming in)\b")
TOPIC_WORDS = [   # first match wins
    ("plan", r"\b(plan|strategy|window|when (do|should|shall|are|will) (i|we) (box|pit|stop)|should (i|we) (box|pit|stop))\b"),
    ("weather", r"\b(weather|rain|raining|forecast|track temp|air temp)\b"),
    ("tyres", r"\b(tyres?|wear|grip|temps?|temperatures?|brakes?|pressures?)\b"),
    ("fuel", r"\b(fuel|battery|ers|energy|deploy|charge)\b"),
    ("gaps", r"\b(gaps?|ahead|behind|interval|how far|catching|where am i|position|leader|leading)\b"),
    ("pace", r"\b(pace|lap ?times?|quick|quicker|faster|slower|delta|how am i doing|losing time|best lap)\b"),
    ("team", r"\b(team ?mate|championship|standings|points|title|constructors|team)\b"),
]


def normalise(text: str) -> str:
    s = re.sub(r"[^a-z0-9' ]+", " ", text.lower().replace("-", " ")).replace("'", "")
    words = [MISHEARD.get(w, w) for w in s.split()]
    out: list[str] = []
    for w in words:   # number words to digits ("twenty two" -> 22)
        if w in UNITS and out and out[-1] in {str(v) for v in TENS.values()}:
            out[-1] = str(int(out[-1]) + UNITS[w])
        elif w in UNITS or w in TEENS or w in TENS:
            out.append(str({**UNITS, **TEENS, **TENS}[w]))
        else:
            out.append(w)
    return " ".join(out)


def understand(text: str) -> dict | None:
    """What the driver wants, from plain words: {"ask": topic}, {"plan": {...}}, {"radio": mode},
    {"coaching": bool}, or None. Plan wishes use "this"/"next" for laps relative to now."""
    s = normalise(text)
    if not s:
        return None
    if re.search(r"\b(say (that )?again|repeat|come again|what did you say|didnt (catch|get) that)\b", s):
        return {"ask": "repeat"}
    if re.search(r"\b(cancel|back to (the )?(plan|original plan|plan a)|your call|forget (it|that)|as you were|scrap that|model plan)\b", s):
        return {"plan": {"reset": True}}
    if re.search(r"\b(no|stop|less|without|enough)( more| the)? coaching\b|\bcoaching off\b", s):
        return {"coaching": False}
    if re.search(r"\bcoaching on\b|\bcoach me\b", s):
        return {"coaching": True}
    if re.search(r"\b(quiet|shut up|stop talking|less talk|radio off|urgent( calls)? only|only urgent)\b", s):
        return {"radio": "urgent"}
    if re.search(r"\b(talk to me|full radio|normal radio|back to (the )?full)\b", s):
        return {"radio": "key"}
    if re.search(r"\b(tell me everything|every call|all the calls)\b", s):
        return {"radio": "all"}

    question = bool(QUESTION.search(s)) or text.strip().endswith("?")
    compound = next((COMPOUND_WORDS[w] for w in s.split() if w in COMPOUND_WORDS), None)
    wish: dict = {}
    if re.search(r"\b(to the end|to the flag|no more stops?|no stop|go the distance|make it to the end|finish on these)\b", s):
        wish["stops_left"] = 0
    elif re.search(r"\b(go long|extend|longer|overcut|later)\b", s):
        wish["timing"] = "late"
    elif re.search(r"\b(go short|undercut|earlier|early|bring (it|the stop) forward)\b", s):
        wish["timing"] = "early"
    elif re.search(r"\b(stay out|staying out|not boxing|dont box|no box|not pitting|dont pit)\b", s):
        wish["not_before"] = "next"
    elif re.search(r"\b1 more stop\b", s):
        wish["stops_left"] = 1
    elif m := re.search(r"\b([1-3]) stop(per)?\b", s):
        wish["stops_total"] = int(m.group(1))
    elif BOX.search(s) and not (question and re.search(r"\b(when|should|shall|what|why)\b", s)):
        if m := re.search(r"\blap (\d+)\b", s):
            wish["box_lap"] = int(m.group(1))
        elif m := re.search(r"\bin (\d+) laps?\b", s):
            wish["box_in"] = int(m.group(1))
        elif re.search(r"\bnext lap\b", s):
            wish["box"] = "next"
        else:
            wish["box"] = "this"
    if compound and (wish or not question):
        wish["compound"] = compound
    if wish:
        return {"plan": wish}
    for topic, pattern in TOPIC_WORDS:
        if re.search(pattern, s):
            return {"ask": topic}
    return None


def resolve(wish: dict, lap: int, stops_made: int) -> dict:
    """understand()'s plan wish as Engineer.change_plan arguments."""
    out = {"reset": bool(wish.get("reset")), "compound": wish.get("compound"), "timing": wish.get("timing"),
           "stops_left": wish.get("stops_left"), "box_lap": wish.get("box_lap"), "not_before_lap": None}
    if wish.get("box") == "this":
        out["box_lap"] = lap
    elif wish.get("box") == "next":
        out["box_lap"] = lap + 1
    elif wish.get("box_in") is not None:
        out["box_lap"] = lap + wish["box_in"]
    if wish.get("not_before") == "next":
        out["not_before_lap"] = lap + 1
    if wish.get("stops_total") is not None:
        out["stops_left"] = max(0, wish["stops_total"] - stops_made)
    return out


# ---------------------------------------------------------------- tools, shared by both engineers
def set_radio(eng, lap, radio: str | None, coaching: bool | None) -> str:
    done = []
    if radio in RADIO_TEXT:
        eng.say("radio", "advice", f"Radio: {RADIO_TEXT[radio]} from now on.", "", lap=lap, voice=radio)
        done.append(f"radio set to {RADIO_TEXT[radio]}")
    if coaching is not None:
        eng.coaching = bool(coaching)
        done.append(f"corner coaching {'on' if coaching else 'off'}")
    return ("Done: " + " and ".join(done) + ".") if done else "Nothing to change."


def run_tool(eng, snap: dict, name: str, args: dict) -> tuple[str, bool]:
    """Run one of the AI's tools; (result for the model, whether it all went as asked)."""
    lap = (snap.get("car") or {}).get("lap")
    try:
        if name == "change_plan":
            def num(k):
                v = args.get(k)
                return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None
            compound = args.get("compound") if args.get("compound") in ALL_COMPOUNDS else None
            timing = args.get("timing") if args.get("timing") in ("early", "late") else None
            return eng.change_plan(snap, box_lap=num("box_lap"), not_before_lap=num("not_before_lap"), compound=compound,
                                   stops_left=num("stops_left"), timing=timing, reset=bool(args.get("reset")))
        if name == "set_radio":
            radio = RADIO_MODES.get(args.get("radio") or "")
            coaching = args.get("coaching") if isinstance(args.get("coaching"), bool) else None
            return set_radio(eng, lap, radio, coaching), True
        return f"Unknown tool {name}.", False
    except Exception as exc:   # tell the model, and keep the radio going
        traceback.print_exc()
        return f"That didn't work: {exc}", False


def basic_reply(eng, snap: dict, intent: dict, reply_to: int | None = None) -> dict:
    car = snap.get("car") or {}
    lap = car.get("lap")
    if "ask" in intent:
        return eng.ask(intent["ask"], snap, reply_to=reply_to)
    if "radio" in intent or "coaching" in intent:
        set_radio(eng, lap, intent.get("radio"), intent.get("coaching"))
        if "coaching" in intent:
            text = "Copy. No more coaching." if not intent["coaching"] else "Copy. Coaching back on."
        else:
            text = {"urgent": "Copy. Urgent calls only.", "key": "Copy. Back to the full radio.", "all": "Copy. You'll hear everything."}[intent["radio"]]
        return eng.say("answer", "advice", text, lap=lap, topic="chat", reply_to=reply_to)
    if not car or not lap:
        return eng.say("answer", "advice", "No data from the game yet.", lap=lap, topic="chat", reply_to=reply_to)
    args = resolve(intent["plan"], lap, car.get("stops") or 0)
    text, ok = eng.change_plan(snap, **args)
    if not ok:
        return eng.say("answer", "advice", f"Negative. {text}", lap=lap, topic="chat", reply_to=reply_to)
    spoken = eng.plan_spoken()
    return eng.say("answer", "advice", f"Copy. {text}", f"Copy. {spoken}" if spoken else None, lap=lap, topic="chat", reply_to=reply_to)


def respond(eng, snap: dict, line: str, alternatives: list[str], source: str, reply_to: int | None = None,
            fresh: Callable[[], dict] | None = None) -> tuple[dict | None, str]:
    """The engineer's reply to a driver line (None: nothing to say), and which engineer gave it.
    reply_to: the id of the driver's line on the radio, set on the reply. fresh: the race now, for
    the AI's tools (its reply can take a few seconds, and the lap may have changed)."""
    lap = (snap.get("car") or {}).get("lap")
    ai = eng.ai
    try:
        text = ai.reply(eng, snap, line, source, lambda name, args: run_tool(eng, fresh() if fresh else snap, name, args))
    except Exception as exc:   # no connection, rate limit, a bad key...: the basic engineer answers
        ai.error = f"{type(exc).__name__}: {exc}"[:300]
        text = None
    if text is not None:
        if text.strip() in (SILENT, ""):
            return None, "ai"
        return eng.say("answer", "advice", text.replace(SILENT, "").strip(), lap=lap, topic="chat", reply_to=reply_to), "ai"
    for t in [line, *alternatives]:
        intent = understand(t)
        if intent:
            return basic_reply(eng, snap, intent, reply_to), "basic"
    if source == "open_mic":
        return None, "basic"
    return eng.say("answer", "advice", "Say again? Try: box this lap, softs next, gap behind, tyres, or what's the plan.",
                   "Say again?", lap=lap, topic="chat", reply_to=reply_to), "basic"
