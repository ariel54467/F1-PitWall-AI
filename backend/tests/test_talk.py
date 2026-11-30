"""Talking to the engineer (app/live/talk.py): the basic engineer, the driver's plan wishes, and the
AI engineer driven by a fake Claude client (no network, no API key needed)."""
import contextlib
import io
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from app.live import talk
from app.live.service import LiveSession
from app.live.talk import TOOLS, understand
from scripts.fake_game import race


@pytest.fixture(autouse=True)
def no_real_api(monkeypatch, tmp_path):
    """Never reach the real API from the tests, whatever the machine's environment says."""
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE", "PITWALL_AI"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(talk, "PROFILES", tmp_path / "no-profiles")


def feed_until(s, lap, laps=12, after=None):
    """Feed the fake race until the player is on `lap` (or to the end); `after` runs once there."""
    done = False
    with contextlib.redirect_stdout(io.StringIO()):
        for _, p in race(laps=laps, hz=10):
            s.feed(p)
            car = s.snapshot().get("car") or {}
            if not done and (car.get("lap") or 0) >= lap and (car.get("lap_distance") or 0) > 300:
                done = True
                if after is None:
                    return
                after(s)
    return s


@pytest.fixture
def mid(tmp_path):
    s = LiveSession(tmp_path, sync=True)
    feed_until(s, 4)
    return s


@pytest.mark.parametrize("line, intent", [
    ("Box this lap for softs!", {"plan": {"box": "this", "compound": "SOFT"}}),
    ("books books", {"plan": {"box": "this"}}),
    ("box next lap", {"plan": {"box": "next"}}),
    ("pit on lap twenty two", {"plan": {"box_lap": 22}}),
    ("box in three laps", {"plan": {"box_in": 3}}),
    ("Mediums next", {"plan": {"compound": "MEDIUM"}}),
    ("can we go to the end?", {"plan": {"stops_left": 0}}),
    ("let's go long", {"plan": {"timing": "late"}}),
    ("box later", {"plan": {"timing": "late"}}),
    ("undercut him", {"plan": {"timing": "early"}}),
    ("stay out, stay out", {"plan": {"not_before": "next"}}),
    ("let's do a two-stop", {"plan": {"stops_total": 2}}),
    ("back to the plan", {"plan": {"reset": True}}),
    ("when should we box?", {"ask": "plan"}),
    ("what's the gap behind", {"ask": "gaps"}),
    ("how are my tires", {"ask": "tyres"}),
    ("is it going to rain", {"ask": "weather"}),
    ("how much battery have I got", {"ask": "fuel"}),
    ("how's my pace", {"ask": "pace"}),
    ("what about the championship", {"ask": "team"}),
    ("say again", {"ask": "repeat"}),
    ("quiet please", {"radio": "urgent"}),
    ("talk to me", {"radio": "key"}),
    ("no more coaching", {"coaching": False}),
    ("banana", None),
])
def test_understand(line, intent):
    assert understand(line) == intent


def test_basic_engineer(mid):
    s, eng = mid, mid.engineer
    lap = s.snapshot()["car"]["lap"]
    model_call = dict(eng.call)
    r = s.hear("box this lap for softs", "voice")
    assert r["engineer"] == "basic" and r["heard"]["kind"] == "driver" and r["heard"]["say"] == ""
    assert r["reply"]["reply_to"] == r["heard"]["id"] and r["reply"]["say"] == "Copy. Box this lap. Softs."
    assert eng.call == eng.call | {"kind": "box", "lap": lap, "compound": "SOFT", "driver": True}
    assert s.ask("plan")["text"].startswith("Box this lap for SOFT")
    assert s.hear("back to the plan")["reply"]["text"].startswith("Copy. New plan")
    assert eng.wants == {} and eng.call["lap"] == model_call["lap"] and not eng.call.get("driver")
    no = s.hear("can we make it to the end?")["reply"]
    assert no["text"].startswith("Negative.") and "flag" in no["text"] and eng.wants == {}
    late = s.hear("let's go long")["reply"]
    assert eng.call["lap"] == model_call["window"][1] and late["text"].startswith("Copy.")
    gap = s.hear("gap behind?")
    assert gap["reply"]["topic"] == "gaps" and gap["reply"]["reply_to"] == gap["heard"]["id"]
    quiet = s.hear("quiet please")
    radio = next(m for m in reversed(eng.messages) if m["kind"] == "radio")
    assert radio["voice"] == "urgent" and quiet["reply"]["text"] == "Copy. Urgent calls only."
    s.hear("no more coaching")
    assert eng.coaching is False
    assert eng.say("coach", "advice", "Turn 3: brake later.")["priority"] == "info"   # written, not read out
    assert s.hear("banana")["reply"]["say"] == "Say again?"
    assert s.hear("banana", "open_mic")["reply"] is None                               # open mic: not for us
    assert s.hear("box lap 99")["reply"]["text"].startswith("Negative.")


def test_driver_box_call_then_wishes_end_at_the_stop(tmp_path):
    s = LiveSession(tmp_path, sync=True)
    feed_until(s, 3, after=lambda s: s.hear("box lap 5 for softs"))
    eng = s.engineer
    box = [m for m in eng.messages if m["text"].startswith("Box, box")]
    assert box and box[0]["lap"] == 5 and "SOFT" in box[0]["text"]          # the driver's own call, on their lap
    assert eng.wants == {}                                                   # the fake driver pitted on lap 7: wishes done


def test_race_brief(mid):
    brief = talk.race_brief(mid.engineer, mid.snapshot(), 0)
    for part in ("<race_state>", "lap 4 of 12", "Plan:", "Gaps:", "Tyres and brakes:", "Running order", "RIVERA (teammate)",
                 "On the radio since the driver last spoke"):
        assert part in brief, part
    assert "No data from the game yet" in talk.race_brief(mid.engineer, {}, 0)


# ---------------------------------------------------------------- the AI engineer, with a fake client
def text(t):
    return SimpleNamespace(type="text", text=t)


def tool(name, **args):
    return SimpleNamespace(type="tool_use", id=f"toolu_{name}", name=name, input=args)


def resp(*blocks, stop="end_turn"):
    return SimpleNamespace(content=list(blocks), stop_reason=stop)


class FakeMessages:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def create(self, **kw):
        self.calls.append(kw | {"messages": list(kw["messages"])})
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def fake_client(*replies):
    return SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages(replies)))


NO_CHANGE = dict(box_lap=None, not_before_lap=None, compound=None, stops_left=None, timing=None, reset=False)


def test_tools_are_strict():
    for t in TOOLS:
        schema = t["input_schema"]
        assert t["strict"] and schema["additionalProperties"] is False and set(schema["required"]) == set(schema["properties"])


def test_ai_engineer(mid, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    s, eng = mid, mid.engineer
    lap = s.snapshot()["car"]["lap"]
    fake = fake_client(
        resp(tool("change_plan", **NO_CHANGE | {"box_lap": lap, "compound": "SOFT"}), stop="tool_use"),
        resp(text("Copy. Box this lap, softs.")),
        resp(text("RIVERA, 0.7 behind. Same pace as you.")),
        resp(tool("set_radio", radio="urgent_only", coaching=False), stop="tool_use"),
        resp(text("Copy, quiet.")),
        resp(text("[silent]")),
    )
    eng.ai.client = fake
    assert eng.ai.status() == {"ai": True, "model": "claude-opus-5-5", "why_not": None, "error": None}

    r = s.hear("box this lap for softs")
    assert r["engineer"] == "ai" and r["reply"]["text"] == "Copy. Box this lap, softs." and r["reply"]["topic"] == "chat"
    assert eng.call["kind"] == "box" and eng.call["compound"] == "SOFT" and eng.call["driver"]
    first, second = fake.beta.messages.calls[:2]
    assert first["model"] == "claude-opus-5-5" and first["fallbacks"] == "default" and first["cache_control"] == {"type": "ephemeral"}
    assert first["output_config"] == {"effort": "low"} and first["tools"] is TOOLS and "thinking" not in first
    said = first["messages"][-1]["content"]
    assert said[-2]["text"].startswith("<race_state>") and said[-1]["text"] == 'Driver: "box this lap for softs"'
    result = second["messages"][-1]["content"][0]
    assert result["type"] == "tool_result" and result["tool_use_id"] == "toolu_change_plan" and "box this lap" in result["content"]
    assert "is_error" not in result

    r = s.hear("and the car behind?")
    third = fake.beta.messages.calls[2]
    assert third["messages"][:len(second["messages"])] == second["messages"]      # append-only: nothing earlier changes
    assert r["reply"]["text"].startswith("RIVERA")

    r = s.hear("less talk, and no coaching")
    assert r["reply"]["text"] == "Copy, quiet." and eng.coaching is False
    assert any(m["kind"] == "radio" and m.get("voice") == "urgent" for m in eng.messages)

    assert s.hear("argh!", "open_mic")["reply"] is None
    assert 'Driver (open mic): "argh!"' in fake.beta.messages.calls[-1]["messages"][-1]["content"][-1]["text"]


def test_ai_engineer_falls_back(mid, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    eng = mid.engineer
    eng.ai.client = fake_client(RuntimeError("no network"))
    r = mid.hear("gap behind?")
    assert r["engineer"] == "basic" and r["reply"]["topic"] == "gaps" and "no network" in eng.ai.status()["error"]

    denied = anthropic.AuthenticationError("invalid x-api-key", body=None, response=httpx2.Response(
        401, request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages")))
    eng.ai.client = fake_client(denied)
    assert mid.hear("tyres?")["engineer"] == "basic"
    st = eng.ai.status()
    assert st["ai"] is False and "turned the key down" in st["why_not"]


def test_ai_status_without_a_key(tmp_path, monkeypatch):
    eng = LiveSession(tmp_path, sync=True).engineer
    st = eng.ai.status()
    assert st["ai"] is False and "ANTHROPIC_API_KEY" in st["why_not"]
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("PITWALL_AI", "off")
    assert "switched off" in eng.ai.status()["why_not"]
