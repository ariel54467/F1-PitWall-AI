"""Drive the running app with a headless browser: a UI smoke test that also saves README screenshots.

Needs the backend on :8000 and the frontend on :5173, plus `pip install playwright`. It uses
Playwright's Chromium if installed (`playwright install chromium`), otherwise Edge or Chrome.

    python -m scripts.screenshots [--event British] [--out some/folder]   (default: docs/img)
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from playwright.sync_api import Browser, Error, Playwright, sync_playwright

OUT = Path(__file__).resolve().parents[2] / "docs" / "img"
# "localhost", not 127.0.0.1: Vite listens on whatever localhost resolves to first, which is
# the IPv6 address ::1 on many Windows machines.
BASE = "http://localhost:5173"


def launch(pw: Playwright) -> Browser:
    """Playwright's own Chromium, or else an installed Edge / Chrome (no download needed)."""
    try:
        return pw.chromium.launch()
    except Error as first:
        for channel in ("msedge", "chrome"):
            try:
                return pw.chromium.launch(channel=channel)
            except Error:
                continue
        raise first


def find_round(year: int, event: str) -> tuple[int, str]:
    """Round number and circuit of the first event of `year` whose name contains `event`."""
    with urllib.request.urlopen(f"{BASE}/api/sessions/events?year={year}", timeout=120) as r:
        events = json.load(r)
    ev = next(e for e in events if event.lower() in e["name"].lower())
    return ev["round"], ev["location"]


def run(event: str, coach_driver: str, out: Path = OUT, year: int = 2026) -> int:
    """Each view is opened through its shareable link (settings in the URL, go=1 runs it)."""
    out.mkdir(parents=True, exist_ok=True)
    rnd, circuit = find_round(year, event)
    errors: list[str] = []
    with sync_playwright() as pw:
        browser = launch(pw)
        page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
        page.on("pageerror", lambda e: errors.append(f"JS error: {e}"))
        page.on("console", lambda m: errors.append(f"console.error: {m.text}") if m.type == "error" else None)

        page.goto(BASE + "/")
        page.get_by_text("Tyre model:").wait_for()
        page.wait_for_timeout(500)
        page.screenshot(path=out / "screen_home.png")

        page.goto(BASE + f"/tyres?circuit={urllib.parse.quote(circuit)}")
        page.get_by_text("Top strategies", exact=True).wait_for(timeout=60_000)
        page.get_by_text("Predicted degradation", exact=True).wait_for(timeout=60_000)
        page.wait_for_timeout(1000)
        page.screenshot(path=out / "screen_tyres.png", full_page=True)

        page.goto(BASE + f"/tyres?circuit={urllib.parse.quote(circuit)}&tab=race&ryear={year}&rround={rnd}&go=1")
        page.get_by_text("Model plan", exact=True).wait_for(timeout=180_000)
        page.wait_for_timeout(500)
        page.screenshot(path=out / "screen_race_compare.png", full_page=True)

        page.goto(BASE + f"/coach?year={year}&round={rnd}&session=Q&driver={coach_driver}&go=1")
        page.get_by_text("Where the time goes", exact=True).wait_for(timeout=180_000)
        page.wait_for_timeout(1500)
        page.screenshot(path=out / "screen_coach.png", full_page=True)
        page.screenshot(path=out / "hero.png", clip={"x": 0, "y": 0, "width": 1440, "height": 1150})

        page.goto(BASE + f"/ers?year={year}&round={rnd}&session=Q&go=1")
        page.get_by_text("Energy plan along the lap", exact=True).wait_for(timeout=180_000)
        page.wait_for_timeout(1500)
        page.screenshot(path=out / "screen_ers.png", full_page=True)

        page.goto(BASE + "/upload")
        page.get_by_text("Validate a file", exact=True).wait_for()
        page.screenshot(path=out / "screen_upload.png")
        browser.close()
    for e in errors:
        print(e)
    print("screenshots saved to", out)
    return 1 if errors else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--event", default="British")
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--driver", default="HAM")
    ap.add_argument("--out", type=Path, default=OUT, help="folder for the screenshots (default: docs/img)")
    ap.add_argument("--base", default=BASE, help=f"address of the running website (default: {BASE})")
    a = ap.parse_args()
    BASE = a.base.rstrip("/")
    sys.exit(run(a.event, a.driver, a.out, a.year))
