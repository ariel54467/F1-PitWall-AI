"""CSV templates and validation (the analysis endpoints also validate on their own)."""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import PlainTextResponse

from app.data.uploads import STINTS_TEMPLATE, TELEMETRY_TEMPLATE, UploadError, parse_stints, parse_telemetry
from app.services import to_records

router = APIRouter(prefix="/upload", tags=["upload"])


@router.get("/template/{kind}", response_class=PlainTextResponse)
def template(kind: Literal["telemetry", "stints"]):
    body = TELEMETRY_TEMPLATE if kind == "telemetry" else STINTS_TEMPLATE
    return PlainTextResponse(body, media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="{kind}_template.csv"'})


@router.post("/validate")
async def validate(kind: Literal["telemetry", "stints"] = Form(...), file: UploadFile = File(...)):
    raw = await file.read()
    try:
        df, warnings = (parse_telemetry if kind == "telemetry" else parse_stints)(raw)
    except UploadError as exc:
        return {"ok": False, "errors": exc.errors, "warnings": []}
    info = {"rows": int(len(df)), "columns": list(df.columns)}
    if kind == "telemetry":
        info["lap_length_m"] = round(float(df["Distance"].iloc[-1] - df["Distance"].iloc[0]), 1)
        info["lap_time_s"] = round(float(df["Time"].iloc[-1]), 3)
    else:
        info["stints"] = int(df["Stint"].nunique())
    return {"ok": True, "errors": [], "warnings": warnings, **info, "preview": to_records(df.head(8))}
