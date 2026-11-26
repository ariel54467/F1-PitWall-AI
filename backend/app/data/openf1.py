"""Minimal client for the free OpenF1 API (https://openf1.org) and MultiViewer circuit data.

Why not FastF1: since 2026, F1's live-timing server requires an F1TV subscription
(HTTP 401 without one), and FastF1 builds on that server. OpenF1 publishes the same timing
and telemetry feeds as a free REST API for 2023 onwards, so anyone can run this project.

* Every response is cached on disk (requests-cache, SQLite). Historical data never
  changes, so each URL is downloaded once.
* Requests are throttled and retried. The interval backs off automatically on HTTP 429
  (rate limited) and recovers slowly.
"""
from __future__ import annotations

import threading
import time
from urllib.parse import quote

import requests
import requests_cache

from app.config import CACHE_DIR

BASE = "https://api.openf1.org/v1"
MULTIVIEWER = "https://api.multiviewer.app/api/v1/circuits"

_http = requests_cache.CachedSession(
    str(CACHE_DIR / "openf1_http"), backend="sqlite", allowable_codes=(200, 404),
    expire_after=requests_cache.NEVER_EXPIRE,
    urls_expire_after={f"{BASE}/meetings*": 6 * 3600, f"{BASE}/sessions*": 6 * 3600},
)
_http.headers["User-Agent"] = "pitwall-ai (portfolio project)"
_lock = threading.Lock()
# Start at ~57 requests/min; on the first 429 settle at the documented ~30/min and stay there.
_state = {"interval": 1.05, "last": 0.0}
# What is being downloaded right now (for the "loading" messages in the UI). Cache hits don't count.
_activity = {"endpoint": None, "at": 0.0, "waiting_until": 0.0, "requests": 0}


class OpenF1Error(RuntimeError):
    pass


def activity() -> dict:
    """The latest real download from OpenF1: which data, how long ago, and whether we're waiting
    out the rate limit."""
    now = time.monotonic()
    return {"endpoint": _activity["endpoint"], "seconds_ago": round(now - _activity["at"], 1) if _activity["at"] else None,
            "rate_limited": _activity["waiting_until"] > now, "requests": _activity["requests"]}


def _wait(seconds: float) -> None:
    _activity["waiting_until"] = time.monotonic() + seconds
    time.sleep(seconds)


def _url(endpoint: str, params: dict | None, filters: list[str] | None) -> str:
    parts = [f"{k}={quote(str(v))}" for k, v in (params or {}).items() if v is not None]
    # Comparison filters like date>=... must keep their operator unescaped.
    parts += [quote(f, safe="<>=:.-T+") for f in (filters or [])]
    return f"{BASE}/{endpoint}" + ("?" + "&".join(parts) if parts else "")


def get(endpoint: str, params: dict | None = None, filters: list[str] | None = None,
        tries: int = 6) -> list[dict]:
    """GET an OpenF1 endpoint. Returns [] when OpenF1 says 'No results found'."""
    url = _url(endpoint, params, filters)
    for attempt in range(tries):
        cached = _http.cache.contains(url=url)
        if not cached:
            _activity.update(endpoint=endpoint, at=time.monotonic(), requests=_activity["requests"] + 1)
            with _lock:  # throttle real network calls across threads
                wait = _state["last"] + _state["interval"] - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                _state["last"] = time.monotonic()
        try:
            resp = _http.get(url, timeout=60)
        except requests.RequestException as exc:
            if attempt == tries - 1:
                raise OpenF1Error(f"OpenF1 unreachable: {exc}") from exc
            _wait(2 * (attempt + 1))
            continue
        if resp.status_code == 429 or resp.status_code >= 500:
            if resp.status_code == 429:
                _state["interval"] = min(max(_state["interval"] * 1.5, 2.1), 6.0)
            retry_after = resp.headers.get("Retry-After")
            _wait(float(retry_after) if retry_after and retry_after.isdigit() else 10 * (attempt + 1))
            continue
        if resp.status_code == 404:
            return []
        if resp.status_code != 200:
            raise OpenF1Error(f"OpenF1 {resp.status_code} for {url}: {resp.text[:200]}")
        data = resp.json()
        return data if isinstance(data, list) else []
    raise OpenF1Error(f"OpenF1 kept rate-limiting {url}")


def circuit_info(circuit_key: int, year: int) -> dict | None:
    """Corner positions (+ typical pit loss) from MultiViewer, which FastF1 also uses."""
    for y in (year, year - 1):
        try:
            resp = _http.get(f"{MULTIVIEWER}/{circuit_key}/{y}", timeout=30)
        except requests.RequestException:
            return None
        if resp.status_code == 200:
            return resp.json()
    return None
