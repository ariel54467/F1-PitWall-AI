"""Live race engineer for the EA SPORTS F1 game: the server listens to the game's UDP telemetry.

    POST /live/start {port}   listen (the Live page does this when it opens)
    GET  /live/state?since=N  everything on the Live page, with radio messages after id N
    GET  /live/radio?since=N  just the radio messages after id N (the page's voice polls this)
    POST /live/ask {topic}    ask the engineer: plan, gaps, tyres, pace, fuel, weather, team, repeat, quiet, talk
    POST /live/say {text}     talk to the engineer in your own words (the AI engineer, or the basic one)
    GET  /live/trace          the current lap and your best lap, every 10 m
    GET  /live/laps/{n}       one lap against your best, corner by corner (the Driving coach view)
    PUT  /live/team           who the team races for, and the championship standings
"""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.live.answers import WHEEL
from app.live.service import service
from app.live.talk import AiEngineer
from app.live.team import TeamSettings, championship

router = APIRouter(prefix="/live", tags=["live"])
ASK_TOPICS = tuple(WHEEL)


class StartRequest(BaseModel):
    port: int = Field(default=20777, ge=0, le=65535)


class TeamIn(BaseModel):
    priority: Literal["team", "me", "teammate", "off"] = "team"
    sprint: bool = False
    my_points: float | None = Field(default=None, ge=0)
    teammate_points: float | None = Field(default=None, ge=0)
    rival_driver: str | None = None
    rival_driver_points: float | None = Field(default=None, ge=0)
    team_points: float | None = Field(default=None, ge=0)
    rival_team: str | None = None
    rival_team_points: float | None = Field(default=None, ge=0)


@router.post("/start")
def start(req: StartRequest | None = None):
    try:
        return service.start((req or StartRequest()).port)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.post("/stop")
def stop():
    return service.stop()


@router.get("/status")
def status():
    return service.status()


@router.get("/state")
def state(since: int = 0):
    out = {"status": service.status()}
    s = service.session
    if s is None:
        return out | {"snapshot": None, "messages": [], "last_id": 0, "laps": [], "strategy": None, "delta": None,
                      "team": TeamSettings().dict(), "championship": None, "talk": AiEngineer().status()}
    snap = s.snapshot()
    eng = s.engineer
    cars = snap.get("cars") or []
    by_index = {c["index"]: c for c in cars}
    me = by_index.get(snap.get("player"))
    mate = by_index.get(snap.get("teammate")) if snap.get("teammate") is not None else None
    race = (snap.get("context") or {}).get("is_race")
    best = eng.laps.get(eng.best) if eng.best is not None else None
    return out | {
        "snapshot": snap, "messages": eng.since(since), "last_id": eng.next_id - 1,
        "laps": eng.laps_view(), "strategy": eng.strategy,
        "delta": s.live_delta(snap), "best": {"lap": eng.best, "time": best["time"]} if best else None,
        "ideal": eng.ideal, "team": eng.team.dict(),
        "championship": championship(cars, me, mate, eng.team) if race and me else None,
        "talk": eng.ai.status(), "coaching": eng.coaching,
    }


@router.get("/radio")
def radio(since: int | None = None):
    """Radio messages after id `since`, light enough to ask several times a second. Without `since`,
    just where the feed is (so a page that opens doesn't read out what was said before). A
    `last_id` below `since` means the server restarted: the page starts again from `last_id`."""
    s = service.session
    if s is None:
        return {"last_id": 0, "messages": []}
    eng = s.engineer
    last = eng.next_id - 1
    return {"last_id": last, "messages": eng.since(since) if since is not None and since <= last else []}


class AskRequest(BaseModel):
    topic: Literal[ASK_TOPICS]


@router.post("/ask")
def ask(req: AskRequest):
    """The answer goes out on the radio (and is returned)."""
    if service.session is None:
        raise HTTPException(409, "Not listening to the game yet")
    return service.session.ask(req.topic)


class SayRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    alternatives: list[str] = Field(default_factory=list, max_length=5)   # other readings from the speech recognition
    source: Literal["voice", "typed", "open_mic"] = "voice"


@router.post("/say")
def say(req: SayRequest):
    """What the driver said (logged on the radio) and the engineer's reply (also on the radio, so
    the page's voice reads it; null when there's nothing to say). Can take a few seconds with the
    AI engineer."""
    if service.session is None:
        raise HTTPException(409, "Not listening to the game yet")
    text = " ".join(req.text.split())
    if not text:
        raise HTTPException(422, "Nothing was said")
    return service.session.hear(text, req.source, [a for a in req.alternatives if a.strip()])


@router.get("/trace")
def trace():
    if service.session is None:
        return {"current": None, "best": None, "best_lap": None, "length": None}
    return service.session.trace()


@router.get("/laps/{lap}")
async def lap(lap: int):
    if service.session is None:
        raise HTTPException(404, "Not listening to the game yet")
    try:
        return await run_in_threadpool(service.session.engineer.lap_analysis, lap)
    except KeyError as exc:
        raise HTTPException(404, exc.args[0]) from exc


@router.get("/team")
def get_team():
    return service.session.engineer.team.dict() if service.session else TeamSettings().dict()


@router.put("/team")
def put_team(body: TeamIn):
    if service.session is None:
        from app.live.service import LiveSession
        service.session = LiveSession(service.out)
    service.session.engineer.team = TeamSettings(**body.model_dump())
    return service.session.engineer.team.dict()
