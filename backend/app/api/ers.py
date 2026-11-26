"""ERS deployment optimiser endpoints (physics simulation, see app/ml/ers.py)."""
from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from app.data import loader
from app.data.schemas import ErsRequest
from app.data.uploads import UploadError, parse_telemetry
from app.ml import corners as C
from app.ml.ers import PRESETS, optimise_lap
from app.services import corner_groups_for, lap_or_404, session_or_404, telemetry_or_404

router = APIRouter(prefix="/ers", tags=["ers"])


def preset_for(year: int | None, preset: str | None):
    name = preset or ("2026" if (year or 0) >= 2026 else "2022-2025")
    return PRESETS[name]


@router.get("/presets")
def presets():
    return {k: asdict(v) for k, v in PRESETS.items()}


@router.post("/optimise")
def optimise(req: ErsRequest):
    s = session_or_404(req.year, req.round, req.session)
    lap = lap_or_404(s, req.driver, req.lap)
    grid = C.prepare_lap(telemetry_or_404(s, lap))
    try:
        out = optimise_lap(grid, preset_for(req.year, req.preset), req.mode, corner_groups_for(s, grid))
    except RuntimeError as exc:
        raise HTTPException(422, str(exc)) from exc
    out["lap"] = loader.lap_label(lap)
    return out


@router.post("/optimise-upload")
async def optimise_upload(file: UploadFile = File(...), preset: str = Form("2026"), mode: str = Form("race"),
                          year: int | None = Form(None), round: int | None = Form(None),
                          session: str | None = Form(None)):
    if preset not in PRESETS or mode not in ("race", "quali"):
        raise HTTPException(422, "preset must be 2022-2025 or 2026; mode race or quali")
    try:
        tel, warnings = parse_telemetry(await file.read())
    except UploadError as exc:
        raise HTTPException(422, {"errors": exc.errors}) from exc
    def work():  # data loading + LP solve block, so keep them off the event loop
        grid = C.prepare_lap(tel)
        groups = corner_groups_for(session_or_404(year, round, session), grid) if (year and round and session) else None
        try:
            return optimise_lap(grid, PRESETS[preset], mode, groups)
        except RuntimeError as exc:
            raise HTTPException(422, str(exc)) from exc

    out = await run_in_threadpool(work)
    out["lap"] = f"Uploaded lap ({file.filename})"
    out["warnings"] = warnings
    return out
