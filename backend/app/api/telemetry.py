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


def _off(m: float) -> str:
    return f"{abs(m):.1%} {'short of' if m < 0 else 'longer than'} its path on track"


def _same_lap(a: pd.Series | None, b: pd.Series | None) -> bool:
    return a is not None and b is not None and a["Driver"] == b["Driver"] and a["LapNumber"] == b["LapNumber"]


def _sound_reference(session, skip: pd.Series, user_lap: pd.Series | None, tries: int = 4,
                     other_driver: bool = False):
    """The fastest other lap of the session whose telemetry passes loader.telemetry_ok
    (with other_driver: the fastest such lap by anyone but user_lap's driver)."""
    laps = loader.valid_laps(session).sort_values("LapTime_s")
    for _, lap in laps.iterrows():
        if _same_lap(lap, skip) or _same_lap(lap, user_lap):
            continue
        if other_driver and user_lap is not None and lap["Driver"] == user_lap["Driver"]:
            continue
        tries -= 1
        tel = telemetry_or_404(session, lap)
        if loader.telemetry_ok(tel):
            return lap, tel
        if tries <= 0:
            return None
    return None


def analyse(user_tel: pd.DataFrame, user_label: str, session, ref_driver, ref_lap,
            user_lap: pd.Series | None = None) -> dict:
    """user_lap: the session's lap-table row for a real lap (None for an uploaded one). It gives
    the driver's name and the official sector times that pin the alignment of the two laps."""
    warnings: list[str] = []
    auto = ref_driver is None and ref_lap is None
    ref = lap_or_404(session, ref_driver, ref_lap)
    # The session's fastest lap against itself says nothing: compare it with the next driver's best.
    alt = _sound_reference(session, ref, user_lap, other_driver=True) if auto and _same_lap(ref, user_lap) else None
    if alt:
        warnings.append(f"This is the session's fastest lap, so the reference is the next fastest driver's best: "
                        f"{loader.lap_label(alt[0])}.")
        ref, ref_tel = alt
    else:
        ref_tel = telemetry_or_404(session, ref)
        bad = loader.telemetry_mismatch(ref_tel)
        if bad is not None and abs(bad) > loader.MAX_DISTANCE_MISMATCH:
            alt = _sound_reference(session, ref, user_lap) if auto else None
            if alt:
                warnings.append(f"The session's fastest lap ({loader.lap_label(ref)}) has broken telemetry (its distance is "
                                f"{_off(bad)}), so the reference is {loader.lap_label(alt[0])}, the fastest lap with sound data.")
                ref, ref_tel = alt
            else:
                warnings.append(f"The reference lap's telemetry looks broken (its distance is {_off(bad)}): "
                                "corner positions and gaps are unreliable.")
    if user_lap is not None:  # uploads may use other X/Y units, so only real laps are checked
        m = loader.telemetry_mismatch(user_tel)
        if m is not None and abs(m) > loader.MAX_DISTANCE_MISMATCH:
            warnings.append(f"This lap's telemetry looks broken (its distance is {_off(m)}): "
                            "corner positions and gaps are unreliable.")
    ref_name = str(ref["Driver"])
    user_name = str(user_lap["Driver"]) if user_lap is not None else "You"
    if user_name == ref_name:  # one driver's two laps: tell them apart by lap number
        user_name, ref_name = f"{user_name} L{int(user_lap['LapNumber'])}", f"{ref_name} L{int(ref['LapNumber'])}"
    return compare_laps(
        user_tel, ref_tel, lambda grid: corner_groups_for(session, grid),
        anchors_for=(lambda grid: C.lap_anchors(grid, ref, user_lap)) if user_lap is not None else None,
        user=(user_label, user_name), ref=(loader.lap_label(ref), ref_name), warnings=warnings)


def compare_laps(user_tel: pd.DataFrame, ref_tel: pd.DataFrame, groups_for, anchors_for=None,
                 user: tuple[str, str] = ("Your lap", "You"), ref: tuple[str, str] = ("Reference", "Reference"),
                 warnings: list[str] | None = None) -> dict:
    """The coach's comparison of two laps: corner by corner, with SHAP-explained tips.

    groups_for(ref_grid) gives the corner complexes on the reference lap's distance grid;
    anchors_for(ref_grid), if given, the sector-line anchors that align the user lap to it.
    user / ref are (label, short name). Used by the Driving coach and the live race engineer."""
    ref_grid = C.prepare_lap(ref_tel)
    length = float(ref_grid["Distance"].iloc[-1])
    user_grid = C.align_lap(user_tel, ref_grid, anchors_for(ref_grid) if anchors_for else None)

    groups = groups_for(ref_grid)
    if not groups:
        raise HTTPException(500, "Circuit corner data unavailable for this session")
    bounds = C.segment_bounds(groups, length)
    C.annotate_apexes(groups, ref_grid, bounds)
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
    for k in ("flat", "apex"):
        table[f"user_{k}"], table[f"ref_{k}"] = ut[k], rt[k]
    table["has_apex"] = rt["has_apex"]
    if shap_df is not None:
        table["explained"] = shap_df[[f for f in C.MODEL_FEATURES if f.startswith("d_")]].sum(axis=1)

    markers = [{"label": g["label"], "distance": g["start"], "x": g["x"], "y": g["y"]} for g in groups]
    us, rs = C.lap_summary(user_grid), C.lap_summary(ref_grid)
    return {
        "user": {"label": user[0], "name": user[1], "summary": us},
        "ref": {"label": ref[0], "name": ref[1], "summary": rs},
        "lap_delta": round(us["lap_time"] - rs["lap_time"], 3),
        "trace": to_records(trace, 2), "corners": to_records(table), "markers": markers,
        "recommendations": recs, "model_used": model is not None,
        "model_metrics": model.metrics if model else None, "warnings": warnings or [],
    }


@router.post("/compare")
def compare(req: CompareRequest):
    s = session_or_404(req.year, req.round, req.session)
    lap = lap_or_404(s, req.driver, req.lap)
    return analyse(telemetry_or_404(s, lap), loader.lap_label(lap), s, req.ref_driver, req.ref_lap, user_lap=lap)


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
    out["warnings"] = warnings + out.get("warnings", [])
    return out
