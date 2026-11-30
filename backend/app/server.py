"""Production entry point: the API under /api and the built website at /, in one process.

    cd frontend && npm run build                                  # writes frontend/dist
    cd backend && uvicorn app.server:app --host 0.0.0.0 --port 8000

For development use app.main:app with the Vite dev server instead (Vite proxies /api to it).
The Dockerfile at the repository root runs this module.
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from app.live.service import service as live_service
from app.main import app as api
from app.main import start_warmup

DIST = Path(os.environ.get("PITWALL_DIST", Path(__file__).resolve().parents[2] / "frontend" / "dist")).resolve()


@asynccontextmanager
async def lifespan(_app):
    start_warmup()   # a mounted app's own startup doesn't run, so do it here
    yield
    live_service.stop()


app = FastAPI(title="PitWall AI", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
app.mount("/api", api)   # interactive API docs at /api/docs
if (DIST / "assets").is_dir():
    # File names carry a content hash, so browsers may cache them for good.
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")


@app.middleware("http")
async def cache_hashed_assets(request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/assets/") and response.status_code == 200:
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
    return response


@app.get("/{path:path}", include_in_schema=False)
def website(path: str):
    """Files in dist are served as they are; any other path is a page of the single-page app,
    so it gets index.html and the app's router shows the right page (deep links work)."""
    target = (DIST / path).resolve()
    if path and target.is_file() and DIST in target.parents:
        return FileResponse(target)
    index = DIST / "index.html"
    if not index.is_file():
        return PlainTextResponse("The website isn't built yet. Run: cd frontend && npm run build", status_code=503)
    return FileResponse(index, headers={"Cache-Control": "no-cache"})
