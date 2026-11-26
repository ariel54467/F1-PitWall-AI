"""Driving coach: compare a lap with a reference lap and explain where time is lost."""
from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from app.data import loader
from app.data.schemas import CompareRequest
from app.data.uploads import UploadError, parse_telemetry
from app.ml import corners as C
from app.ml.corner_model import corner_recommendations, headline
from app.services import (corner_groups_for, corner_model, lap_or_404, session_or_404, telemetry_or_404,
                          to_records)

router = APIRouter(prefix="/telemetry", tags=["telemetry"])


def analyse(user_tel: pd.DataFrame, user_label: str, session, ref_driver, ref_lap) -> dict:
    ref = lap_or_404(session, ref_driver, ref_lap)
    ref_grid = C.prepare_lap(telemetry_or_404(session, ref))
    length = float(ref_grid["Distance"].iloc[-1])
    user_grid = C.prepare_lap(user_tel, ref_length=length)

    groups = corner_groups_for(session, ref_grid)
    if not groups:
        raise HTTPException(500, "Circuit corner data unavailable for this session")
    bounds = C.segment_bounds(groups, length)
    ut, rt = C.lap_corner_table(user_grid, groups, bounds), C.lap_corner_table(ref_grid, groups, bounds)
    deltas = C.corner_deltas(ut, rt)

    model = corner_model()
    shap_df = model.explain(deltas) if model else None
    recs = corner_recommendations(deltas, shap_df)
    for r in recs:
        r["headline"] = headline(r)

    delta = C.delta_trace(user_grid, ref_grid)
    n = len(delta)
    trace = pd.DataFrame({
        "distance": ref_grid["Distance"][:n], "delta": delta,
        "speed_user": user_grid["Speed"][:n], "speed_ref": ref_grid["Speed"][:n],
        "throttle_user": user_grid["Throttle"][:n], "throttle_ref": ref_grid["Throttle"][:n],
        "brake_user": user_grid["Brake"][:n].astype(int), "brake_ref": ref_grid["Brake"][:n].astype(int),
    })
    if "X" in ref_grid:
        trace["x"], trace["y"] = ref_grid["X"][:n], ref_grid["Y"][:n]
    trace = trace.iloc[::2]  # 10 m resolution is plenty for charts

    table = deltas[["corner", "start", "end", C.TARGET]].rename(columns={C.TARGET: "time_lost"})
    for k in C.FEATURE_NAMES:
        table[f"user_{k}"], table[f"ref_{k}"] = ut[k], rt[k]
    if shap_df is not None:
        table["explained"] = shap_df[[f for f in C.MODEL_FEATURES if f.startswith("d_")]].sum(axis=1)

    markers = [{"label": g["label"], "distance": g["start"], "x": g["x"], "y": g["y"]} for g in groups]
    us, rs = C.lap_summary(user_grid), C.lap_summary(ref_grid)
    return {
        "user": {"label": user_label, "summary": us},
        "ref": {"label": loader.lap_label(ref), "summary": rs},
        "lap_delta": round(us["lap_time"] - rs["lap_time"], 3),
        "trace": to_records(trace, 2), "corners": to_records(table), "markers": markers,
        "recommendations": recs, "model_used": model is not None,
        "model_metrics": model.metrics if model else None,
    }


@router.post("/compare")
def compare(req: CompareRequest):
    s = session_or_404(req.year, req.round, req.session)
    lap = lap_or_404(s, req.driver, req.lap)
    return analyse(telemetry_or_404(s, lap), loader.lap_label(lap), s, req.ref_driver, req.ref_lap)


@router.post("/compare-upload")
async def compare_upload(file: UploadFile = File(...), year: int = Form(...), round: int = Form(...),
                         session: str = Form("Q"), ref_driver: str | None = Form(None),
                         ref_lap: int | None = Form(None)):
    try:
        tel, warnings = parse_telemetry(await file.read())
    except UploadError as exc:
        raise HTTPException(422, {"errors": exc.errors}) from exc
    def work():  # data loading blocks, so keep it off the event loop
        s = session_or_404(year, round, session)
        return analyse(tel, f"Uploaded lap ({file.filename})", s, ref_driver or None, ref_lap)

    out = await run_in_threadpool(work)
    out["warnings"] = warnings
    return out
