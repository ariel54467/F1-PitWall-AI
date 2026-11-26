"""PitWall AI backend. Run with:  uvicorn app.main:app --reload  (from the backend folder)."""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import ers, sessions, telemetry, tyres, upload
from app.config import CORS_ORIGINS
from app.ml.corner_model import MODEL_PATH as CORNER_MODEL_PATH
from app.ml.tyre_model import MODEL_PATH as TYRE_MODEL_PATH

app = FastAPI(title="PitWall AI", version="1.0.0",
              description="F1 tyre strategy, driving coach and ERS optimiser built on OpenF1 data.")
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])

for module in (sessions, tyres, telemetry, ers, upload):
    app.include_router(module.router)


@app.get("/health")
def health():
    return {"status": "ok", "models": {"tyre": TYRE_MODEL_PATH.exists(), "corner": CORNER_MODEL_PATH.exists()}}
