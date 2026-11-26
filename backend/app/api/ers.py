"""ERS deployment optimiser endpoints (physics simulation, see app/ml/ers.py)."""
from __future__ import annotations

from dataclasses import asdict, replace

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from app.data import loader
from app.data.schemas import ErsOverrides, ErsRequest
from app.data.uploads import UploadError, parse_telemetry
from app.ml import corners as C
from app.ml.ers import PRESETS, ErsRules, optimise_lap
from app.services import corner_groups_for, lap_or_404, session_or_404, telemetry_or_404

router = APIRouter(prefix="/ers", tags=["ers"])
TAPER_WIDTH_KMH = 60.0   # used when a taper is switched on with only one end given


def preset_for(year: int | None, preset: str | None) -> ErsRules:
    name = preset or ("2026" if (year or 0) >= 2026 else "2022-2025")
    return PRESETS[name]


def apply_overrides(rules: ErsRules, overrides: ErsOverrides | None) -> ErsRules:
    """The preset with any 'what if' changes applied (and marked as custom in its name)."""
    changes = overrides.model_dump(exclude_none=True) if overrides else {}
    if not changes:
        return rules
    r = replace(rules, **changes)
    if (r.taper_start_kmh is None) != (r.taper_end_kmh is None):   # a taper needs both ends
        if r.taper_start_kmh is None:
            r = replace(r, taper_start_kmh=r.taper_end_kmh - TAPER_WIDTH_KMH)
        else:
            r = replace(r, taper_end_kmh=r.taper_start_kmh + TAPER_WIDTH_KMH)
    if r.taper_start_kmh is not None and r.taper_end_kmh <= r.taper_start_kmh:
        raise HTTPException(422, "The deploy taper must end at a higher speed than it starts")
    return replace(r, name=f"{rules.name} (custom)")


@router.get("/presets")
def presets():
    return {k: asdict(v) for k, v in PRESETS.items()}


@router.post("/optimise")
def optimise(req: ErsRequest):
    s = session_or_404(req.year, req.round, req.session)
    lap = lap_or_404(s, req.driver, req.lap)
    tel = telemetry_or_404(s, lap)
    grid = C.prepare_lap(tel)
    rules = apply_overrides(preset_for(req.year, req.preset), req.overrides)
    try:
        out = optimise_lap(grid, rules, req.mode, corner_groups_for(s, grid))
    except RuntimeError as exc:
        raise HTTPException(422, str(exc)) from exc
    out["lap"] = loader.lap_label(lap)
    m = loader.telemetry_mismatch(tel)
    if m is not None and abs(m) > loader.MAX_DISTANCE_MISMATCH:
        out["warnings"] = [f"This lap's telemetry looks broken (its distance is {abs(m):.1%} off its path on track), "
                           "so zone positions are unreliable. Pick another lap if you can."]
    return out


@router.post("/optimise-upload")
async def optimise_upload(file: UploadFile = File(...), preset: str = Form("2026"), mode: str = Form("race"),
                          year: int | None = Form(None), round: int | None = Form(None),
                          session: str | None = Form(None), overrides: str | None = Form(None)):
    if preset not in PRESETS or mode not in ("race", "quali"):
        raise HTTPException(422, "preset must be 2022-2025 or 2026; mode race or quali")
    try:
        extra = ErsOverrides.model_validate_json(overrides) if overrides else None
    except ValidationError as exc:
        raise HTTPException(422, f"Invalid rule settings: {exc.errors()[0]['msg']}") from exc
    rules = apply_overrides(PRESETS[preset], extra)
    try:
        tel, warnings = parse_telemetry(await file.read())
    except UploadError as exc:
        raise HTTPException(422, {"errors": exc.errors}) from exc
    def work():  # data loading + LP solve block, so keep them off the event loop
        grid = C.prepare_lap(tel)
        groups = corner_groups_for(session_or_404(year, round, session), grid) if (year and round and session) else None
        try:
            return optimise_lap(grid, rules, mode, groups)
        except RuntimeError as exc:
            raise HTTPException(422, str(exc)) from exc

    out = await run_in_threadpool(work)
    out["lap"] = f"Uploaded lap ({file.filename})"
    out["warnings"] = warnings
    return out
