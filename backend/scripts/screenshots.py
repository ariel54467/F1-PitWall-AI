"""Drive the running app with a headless browser: a UI smoke test that also saves README screenshots.

Needs the backend on :8000 and the frontend on :5173, plus `pip install playwright && playwright install chromium`.

    python -m scripts.screenshots [--event British]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

OUT = Path(__file__).resolve().parents[2] / "docs" / "img"
BASE = "http://127.0.0.1:5173"


def pick_option(page: Page, label: str, contains: str | re.Pattern) -> None:
    """Select the first option of the <select> under `label` whose text matches `contains`."""
    caption = page.locator("span.label", has_text=re.compile(f"^{re.escape(label)}$"))
    sel = page.locator("label", has=caption).locator("select").first
    opt = sel.locator("option", has_text=contains).first
    opt.wait_for(state="attached", timeout=90_000)
    sel.select_option(value=opt.get_attribute("value"))


def run(event: str, coach_driver: str) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
        page.on("pageerror", lambda e: errors.append(f"JS error: {e}"))

        page.goto(BASE + "/")
        page.get_by_text("Tyre model:").wait_for()
        page.screenshot(path=OUT / "screen_home.png")

        page.goto(BASE + "/tyres")
        page.get_by_text("Top strategies", exact=True).wait_for(timeout=60_000)
        page.get_by_text("Predicted degradation", exact=True).wait_for(timeout=60_000)
        page.wait_for_timeout(800)
        page.screenshot(path=OUT / "screen_tyres.png", full_page=True)
        page.get_by_role("button", name="Compare with a real race").click()
        pick_option(page, "Grand Prix", event)
        page.get_by_role("button", name="Load race").click()
        page.get_by_text("Model plan", exact=True).wait_for(timeout=180_000)
        page.wait_for_timeout(500)
        page.screenshot(path=OUT / "screen_race_compare.png", full_page=True)

        page.goto(BASE + "/coach")
        pick_option(page, "Grand Prix", event)
        pick_option(page, "Session", re.compile(r"^Qualifying$"))
        pick_option(page, "Driver", coach_driver)
        page.get_by_role("button", name="Analyse lap").click()
        page.get_by_text("Where you lose time", exact=True).wait_for(timeout=180_000)
        page.wait_for_timeout(1500)
        page.screenshot(path=OUT / "screen_coach.png", full_page=True)
        page.screenshot(path=OUT / "hero.png", clip={"x": 0, "y": 0, "width": 1440, "height": 1150})

        page.goto(BASE + "/ers")
        pick_option(page, "Grand Prix", event)
        pick_option(page, "Session", re.compile(r"^Qualifying$"))
        page.get_by_role("button", name="Optimise ERS").click()
        page.get_by_text("Energy plan along the lap", exact=True).wait_for(timeout=180_000)
        page.wait_for_timeout(1500)
        page.screenshot(path=OUT / "screen_ers.png", full_page=True)

        page.goto(BASE + "/upload")
        page.get_by_text("Validate a file", exact=True).wait_for()
        page.screenshot(path=OUT / "screen_upload.png")
        browser.close()
    for e in errors:
        print(e)
    print("screenshots saved to", OUT)
    return 1 if errors else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--event", default="British")
    ap.add_argument("--driver", default="HAM")
    a = ap.parse_args()
    sys.exit(run(a.event, a.driver))
