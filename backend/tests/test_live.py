"""The live race engineer, driven by scripts/fake_game.py's made-up race in the F1 25 UDP format."""
import contextlib
import io
import socket
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from app.api.tyres import run_strategy
from app.data.schemas import CurrentStateIn, StrategyRequest
from app.data.uploads import parse_telemetry
from app.live.answers import WHEEL, pressed_actions
from app.live.service import LiveSession, service
from app.live.team import TeamSettings, championship, pit_calls, race_points, team_calls
from app.main import app
from app.services import tyre_model
from scripts.fake_game import race


@pytest.fixture(scope="module")
def raced(tmp_path_factory):
    out = tmp_path_factory.mktemp("game")
    s = LiveSession(out, sync=True)
    s.engineer.team = TeamSettings(priority="team", my_points=120, teammate_points=95, rival_driver="KOWALSKI",
                                   rival_driver_points=131, team_points=215, rival_team="Red Bull Racing",
                                   rival_team_points=240)
    with contextlib.redirect_stdout(io.StringIO()):
        for _, p in race(laps=12, hz=10):
            s.feed(p)
    return s, out


def texts(s, priority=None):
    return [m["text"] for m in s.engineer.messages if priority is None or m["priority"] == priority]


def test_records_every_channel(raced):
    s, out = raced
    (folder,) = out.iterdir()
    laps = sorted(folder.glob("lap*.csv"))
    assert len(laps) >= 8
    header = laps[0].read_text().splitlines()[0].split(",")
    for col in ("TyreInnerFL", "BrakeTempFR", "SlipRatioFL", "SurfaceRL", "BrakePressure", "Fuel", "ERS"):
        assert col in header
    df, warnings = parse_telemetry(laps[0].read_bytes())   # still a valid upload
    assert not warnings and len(df) > 100


def test_strategy_calls(raced):
    s, _ = raced
    said = texts(s)
    assert any(t.startswith("Plan: box on lap") for t in said)
    assert "Safety car! Safety car deployed." in said
    # under the safety car the stop is cheap: box this lap, and say why
    assert any(t.startswith("Box this lap for HARD") and "under the safety car" in t for t in said)
    assert any(t.startswith("Box, box.") for t in said)
    assert any(t.startswith("Stay out to the flag") for t in said)     # re-planned on the new tyres
    # no box call once the stop is made (the out-lap reads the new tyres, not the old ones)
    pit_done = next(m["lap"] for m in s.engineer.messages if m["text"].startswith("New hards fitted"))
    assert not any(m["text"].startswith("Box") and m["lap"] > pit_done for m in s.engineer.messages)


def test_team_calls_in_the_race(raced):
    s, _ = raced
    said = texts(s)
    assert any("let RIVERA through" in t for t in said)
    assert any("RIVERA is in the pits too" in t or "Stay out one more lap" in t for t in said)   # no blind double-stack
    assert any(t.startswith("As it stands you score") and "Drivers' title" in t and "Constructors'" in t for t in said)
    assert any(t.startswith("Chequered flag!") for t in said)


def test_coaching_uses_game_channels(raced):
    s, _ = raced
    said = texts(s)
    assert any(t.startswith("Lock-up at C3") for t in said)
    assert any(t.startswith("Off track at C5") for t in said)
    assert any("Rear tyres are overheating" in t for t in said)
    assert any(t.startswith("Front wing damage") for t in said)
    laps = s.engineer.laps_view()
    assert [lap["lap"] for lap in laps] == list(range(1, 12))   # the race stops on the line, before lap 12 is closed
    best = next(lap for lap in laps if lap["is_best"])
    assert not best["pit"] and not best["neutralised"] and not best["invalid"]
    a = s.engineer.lap_analysis(4)            # wheelspin and soft braking at C3 on lap 4
    c3 = next(r for r in a["recommendations"] if r["corner"] == "C3")
    features = {c["feature"] for c in c3["causes"]}
    assert {"Wheelspin (game data)", "Brake pressure (game data)"} <= features
    assert a["game"]["thermal"]["tyre_inner"]["RL"] > 0


def test_wheel_buttons_ask_the_engineer(raced):
    s, _ = raced
    answers = [m for m in s.engineer.messages if m["kind"] in ("answer", "radio")]
    gaps = next(m for m in answers if m.get("topic") == "gaps")          # UDP Action 2 on lap 3
    assert gaps["lap"] == 3 and gaps["priority"] == "advice" and "RIVERA (your teammate) behind" in gaps["text"]
    plan = next(m for m in answers if m.get("topic") == "plan")          # UDP Action 1 on lap 5
    assert plan["text"].startswith("Plan A: box on lap") and plan["say"].startswith("Plan A.")
    quiet = next(m for m in answers if m["kind"] == "radio")              # UDP Action 9 on lap 11
    assert quiet["voice"] == "toggle"
    assert pressed_actions(0, 0x00300000) == [1, 2] and pressed_actions(0x00100000, 0x00100000) == []
    assert WHEEL[0] == "plan" and WHEEL[8] == "quiet"


def test_answers(raced):
    s, _ = raced
    for topic in WHEEL[:7]:
        m = s.ask(topic)
        assert m["kind"] == "answer" and m["topic"] == topic and m["text"] and m["say"], topic
    assert "Core temperatures" in s.ask("tyres")["text"]
    assert "As it stands" in s.ask("team")["text"]
    last_call = next(m for m in reversed(s.engineer.messages) if m["priority"] in ("urgent", "advice")
                     and m["kind"] not in ("answer", "radio"))
    assert s.ask("repeat")["text"] == last_call["text"]
    assert s.ask("quiet")["voice"] == "toggle"
    with pytest.raises(KeyError):
        s.ask("nonsense")


def test_snapshot(raced):
    s, _ = raced
    snap = s.snapshot()
    assert snap["context"]["track"] == "Silverstone" and snap["context"]["is_race"]
    assert snap["teammate"] == 1 and snap["cars"][0]["position"] == 1
    assert set(snap["car"]["tyre_wear"]) == {"RL", "RR", "FL", "FR"}
    assert s.trace()["best"]["speed"]


def test_wear_limit_forces_a_stop():
    tm = tyre_model()
    req = StrategyRequest(circuit="Silverstone", season=2025, track_temp=34, air_temp=23, total_laps=20,
                          current=CurrentStateIn(laps_completed=6, compound="MEDIUM", tyre_age=6, used_compounds=["MEDIUM"]))
    free = run_strategy(tm, req, simulate=False, min_stint=2)
    capped = run_strategy(tm, req, simulate=False, min_stint=2, current_limit=0)
    assert capped["strategies"][0]["pit_laps"][0] == 6            # worn out: box at the end of this lap
    assert free["strategies"][0]["pit_laps"][0] >= 6


def car(i, pos, gap, team="Ferrari", pace=90.0, name=None, **kw):
    return {"index": i, "name": name or f"CAR{i}", "team": team, "position": pos, "gap_ahead": gap, "pace": pace,
            "in_pit": False, "retired": False, "compound": "MEDIUM", "tyre_age": 5, "stops": 0, **kw}


def test_team_orders():
    ahead, me, mate, behind = car(5, 4, 2.0), car(0, 5, 1.8, "McLaren", 90.4), car(1, 6, 0.6, "McLaren", 90.0), car(7, 7, 3.0)
    cars = [ahead, me, mate, behind]
    team = TeamSettings(priority="team")
    assert [c["code"] for c in team_calls(cars, me, mate, team, laps_left=10)] == ["swap"]
    assert team_calls(cars, me, mate, TeamSettings(priority="me"), laps_left=10) == []   # we race for your title
    assert [c["code"] for c in team_calls(cars, me, mate, TeamSettings(priority="teammate"), laps_left=10)] == ["swap"]
    mate["pace"] = 90.4                                  # same pace, nobody near: hold position
    ahead["gap_ahead"], me["gap_ahead"] = 5.0, 5.0
    assert [c["code"] for c in team_calls(cars, me, mate, team, laps_left=10)] == ["hold"]
    # teammate ahead, a rival close behind you: defend for the team
    cars2 = [car(1, 4, 2.0, "McLaren"), car(0, 5, 1.5, "McLaren"), car(7, 6, 0.7)]
    assert "rear_gunner" in [c["code"] for c in team_calls(cars2, cars2[1], cars2[0], team, laps_left=10)]


def test_points_and_pit_teamwork():
    assert race_points(1) == 25 and race_points(10) == 1 and race_points(11) == 0 and race_points(1, sprint=True) == 8
    me, mate, rival = car(0, 3, 1.0, "McLaren"), car(1, 4, 1.0, "McLaren"), car(2, 1, None, "Red Bull Racing", name="KOWALSKI")
    s = TeamSettings(my_points=100, rival_driver="KOWALSKI", rival_driver_points=110, team_points=180,
                     rival_team="Red Bull Racing", rival_team_points=170)
    c = championship([rival, me, mate], me, mate, s)
    assert (c["me"], c["teammate"], c["team"]) == (15, 12, 27)
    assert c["wdc_gap"] == 100 + 15 - (110 + 25) and c["wcc_gap"] == 180 + 27 - (170 + 25)
    mate["in_pit"] = True
    assert pit_calls(me, mate, None, None, True, 10, stay_cost=1.2)[0]["text"].startswith("Stay out one more lap")
    assert pit_calls(me, mate, None, None, True, 10, stay_cost=9.0)[0]["text"].endswith("staying out costs more.")
    behind = car(7, 4, 1.2, in_pit=True)
    cover = pit_calls(me, None, behind, {"earliest": 9, "latest": 12}, False, 10, None)
    assert cover[0]["code"] == "cover" and "box this lap" in cover[0]["text"]


def test_listens_over_udp(tmp_path, monkeypatch):
    monkeypatch.setenv("PITWALL_AI", "off")     # the basic engineer: never the real API from a test
    service.stop()
    service.session, service.out = None, tmp_path
    client = TestClient(app)
    try:
        with ThreadPoolExecutor(2) as pool:   # a page in React's dev mode asks twice at once
            starts = list(pool.map(lambda _: client.post("/live/start", json={"port": 0}).json(), range(2)))
        port = starts[0]["port"]
        assert starts[1]["port"] == port and client.get("/live/status").json()["listening"]
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sent = 0
        for _, p in race(laps=10, hz=10):
            sock.sendto(p, ("127.0.0.1", port))
            sent += 1
            if sent % 200 == 0:
                time.sleep(0.01)          # don't overrun the receive buffer
            if sent > 3000:
                break
        for _ in range(100):
            st = client.get("/live/state").json()
            if st["status"]["packets"] >= 2500:
                break
            time.sleep(0.05)
        assert st["status"]["listening"] and st["status"]["packets"] >= 2500
        assert st["snapshot"]["context"]["track"] == "Silverstone"
        assert any(m["kind"] == "session" for m in st["messages"])
        assert client.put("/live/team", json={"priority": "teammate"}).json()["priority"] == "teammate"
        start = client.get("/live/radio").json()               # no `since`: where the feed is, nothing old
        assert start["messages"] == [] and start["last_id"] >= 1
        answer = client.post("/live/ask", json={"topic": "fuel"}).json()
        assert answer["kind"] == "answer" and answer["id"] == start["last_id"] + 1
        feed = client.get(f"/live/radio?since={start['last_id']}").json()
        assert [m["id"] for m in feed["messages"]] == [answer["id"]]
        assert client.get("/live/radio?since=999999").json()["messages"] == []   # after a server restart
        assert client.post("/live/ask", json={"topic": "nonsense"}).status_code == 422
        said = client.post("/live/say", json={"text": " gap  behind? ", "source": "typed"}).json()
        assert said["heard"]["kind"] == "driver" and said["heard"]["text"] == "gap behind?" and said["engineer"] == "basic"
        assert said["reply"]["topic"] == "gaps" and said["reply"]["reply_to"] == said["heard"]["id"]
        assert client.post("/live/say", json={"text": "   "}).status_code == 422
        assert client.post("/live/say", json={"text": "hi", "source": "shouting"}).status_code == 422
        talk = client.get("/live/state").json()["talk"]
        assert talk["ai"] is False and "PITWALL_AI=off" in talk["why_not"]
        assert client.get("/live/laps/99").status_code == 404
    finally:
        client.post("/live/stop")
        service.session = None
