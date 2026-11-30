"""Check the static demo build like a visitor would, served the way GitHub Pages serves it.

Each one-click demo must work, and so must the choices the demo claims to cover (any driver of
the demo session, any circuit, live mode, any race of the season). Things outside it must be
greyed out as "(not in demo)", or say so when a link asks for them, instead of failing silently. Build first (frontend/: `npm run build:demo`, with DEMO_BASE set
to test a sub-path), then from backend/:

    python -m scripts.check_demo [--base /F1-Machine-Learning/] [--dist ../frontend/dist]

Needs `pip install playwright` (and `playwright install chromium`, or an installed Edge/Chrome).
"""
from __future__ import annotations

import argparse
import http.server
import re
import sys
import threading
import urllib.parse
from pathlib import Path

from playwright.sync_api import Page, expect, sync_playwright

from scripts.screenshots import launch

DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
MISSING = "This static demo only has saved results"   # DEMO_MISSING in frontend/src/lib/api.ts
UPLOAD_OFF = "Uploads need the PitWall AI server"     # DEMO_UPLOAD


def pages_server(dist: Path, base: str, port: int) -> http.server.ThreadingHTTPServer:
    """dist/ served like GitHub Pages: under `base`, /x from x.html if there is one, else 404.html."""
    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(dist), **kwargs)

        def log_message(self, *args):
            pass

        def translate_path(self, path: str) -> str:
            p = urllib.parse.urlsplit(path).path
            if p == base.rstrip("/"):
                p = base   # the directory itself: answered with a redirect to base, as on Pages
            if not p.startswith(base):
                return str(dist / "__missing__")
            target = super().translate_path("/" + p[len(base):])
            if not Path(target).exists() and Path(target + ".html").is_file():
                target += ".html"
            return target

        def send_error(self, code, message=None, explain=None):
            if code != 404:
                return super().send_error(code, message, explain)
            body = (dist / "404.html").read_bytes()
            self.send_response(404)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def no_missing(page: Page) -> None:
    expect(page.get_by_text(MISSING)).to_have_count(0)


def run(dist: Path, base: str, port: int) -> int:
    if not (dist / "demo" / "index.json").is_file():
        print(f"{dist} has no demo build: run `npm run build:demo` in frontend/ first")
        return 2
    base = "/" + base.strip("/") + "/" if base.strip("/") else "/"
    server = pages_server(dist, base, port)
    root = f"http://127.0.0.1:{port}{base}"
    results: list[tuple[str, str | None]] = []
    errors: list[str] = []
    bad: list[str] = []
    expected_404 = {"on": False}

    with sync_playwright() as pw:
        browser = launch(pw)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.set_default_timeout(15_000)
        page.on("pageerror", lambda e: errors.append(f"JS error: {e}"))
        page.on("console", lambda m: errors.append(f"console: {m.text}")
                if m.type == "error" and not expected_404["on"] else None)
        page.on("response", lambda r: bad.append(f"{r.status} {r.url}") if r.status >= 400 and "/demo/" in r.url else None)

        def check(name: str, fn) -> None:
            try:
                fn()
                results.append((name, None))
            except Exception as exc:  # noqa: BLE001 - report every failure, keep checking
                results.append((name, str(exc).strip().splitlines()[0][:300]))

        def open_demo(title: str) -> None:
            page.goto(root)
            page.get_by_role("link", name=re.compile(title)).click()

        def home():
            page.goto(root)
            expect(page.get_by_text("Static demo:").first).to_be_visible()
            expect(page.get_by_text("static demo (saved results)")).to_be_visible()
            expect(page.get_by_text("How accurate is it?")).to_be_visible()

        def coach_demo():
            open_demo("Hamilton vs pole")
            expect(page.get_by_text("Where the time goes", exact=True)).to_be_visible()
            expect(page.get_by_text("ANT (reference)", exact=True)).to_be_visible()
            expect(page.get_by_text("HAM", exact=True).first).to_be_visible()

        # A select inside its <label> is named by the label plus its selected option ("Driver HAM · …").
        driver_select = lambda: page.get_by_role("combobox", name=re.compile(r"^Driver\b"))  # noqa: E731

        def analyse(driver: str | None = None, ref: str | None = None) -> None:
            if driver:
                driver_select().select_option(driver)
            if ref:
                page.get_by_role("combobox", name=re.compile(r"^Reference driver\b")).select_option(ref)
            page.get_by_role("button", name="Analyse lap").click()

        def coach_every_driver():
            options = driver_select().locator("option").all()
            drivers = [o.get_attribute("value") for o in options if o.get_attribute("value")]
            assert len(drivers) >= 20, f"only {len(drivers)} drivers listed"
            for d in drivers:
                analyse(d)
                expect(page.get_by_text(d, exact=True).first).to_be_visible()   # the result's name tile
                no_missing(page)

        def coach_pole():
            analyse("ANT")
            expect(page.get_by_text("This is the session's fastest lap")).to_be_visible()
            expect(page.get_by_text("LEC (reference)", exact=True)).to_be_visible()

        def not_in_demo(option) -> None:
            expect(option).to_be_disabled()
            expect(option).to_contain_text("(not in demo)")

        def coach_not_saved():
            # A comparison the demo doesn't have is greyed out, and a link that asks for it says so.
            driver_select().select_option("VER")
            not_in_demo(page.get_by_role("combobox", name=re.compile(r"^Reference driver\b")).locator("option[value='RUS']"))
            page.goto(root + "coach?year=2026&round=9&session=Q&driver=VER&ref_driver=RUS")
            expect(page.get_by_text(MISSING)).to_be_visible()
            expect(page.get_by_role("button", name="Analyse lap")).to_be_disabled()

        def coach_other_year():
            not_in_demo(page.get_by_label("Season").locator("option[value='2025']"))

        def race_demo():
            open_demo("Model vs the real race")
            expect(page.get_by_text("Model plan", exact=True)).to_be_visible()
            expect(page.get_by_text("P1", exact=True)).to_be_visible()

        def every_race():
            picker = page.get_by_label("Grand Prix")
            rounds = [o.get_attribute("value") for o in picker.locator("option:not([disabled])").all()]
            assert len(rounds) >= 20, f"only {len(rounds)} races listed"
            for r in rounds:
                picker.select_option(r)
                page.get_by_role("button", name="Load race").click()
                expect(page.get_by_text("Model plan", exact=True)).to_be_visible()
                expect(page.get_by_role("button", name="Load race")).to_be_enabled()
                no_missing(page)
            page.get_by_role("tab", name="Plan / live").click()   # re-planned with the last race's settings
            expect(page.get_by_text("Top strategies", exact=True)).to_be_visible()
            no_missing(page)

        def live(start: str):
            page.goto(root + start)
            if "tab=race" in start:
                expect(page.get_by_text("Model plan", exact=True)).to_be_visible()
                page.get_by_role("tab", name="Plan / live").click()
            expect(page.get_by_text("Top strategies", exact=True)).to_be_visible()
            page.get_by_role("tab", name="Live: box or stay out?").click()
            slider = page.get_by_role("slider", name="Laps completed")
            slider.focus()
            for key in ["ArrowRight"] * 3 + ["ArrowLeft"] * 8:
                page.keyboard.press(key)
                page.wait_for_timeout(350)
                no_missing(page)
            expect(page.get_by_text(re.compile(r"^Lap 15 of \d+$"))).to_be_visible()
            page.get_by_role("button", name="Safety car / VSC now?").click()
            expect(page.get_by_text("A stop this lap costs")).to_be_visible()
            page.wait_for_timeout(500)
            no_missing(page)
            expect(page.get_by_text("Top strategies", exact=True)).to_be_visible()

        def every_circuit():
            page.goto(root + "tyres")
            expect(page.get_by_text("Top strategies", exact=True)).to_be_visible()
            picker = page.get_by_label("Circuit")
            names = [o.inner_text() for o in picker.locator("option").all()]
            assert len(names) >= 20, f"only {len(names)} circuits listed"
            for name in names:
                picker.select_option(name)
                page.wait_for_timeout(250)
                expect(page.get_by_text("Predicted degradation", exact=True)).to_be_visible()
                no_missing(page)

        def ers_demo():
            open_demo("2026 energy plan")
            expect(page.get_by_text("Energy plan along the lap", exact=True)).to_be_visible()
            page.get_by_label("Mode").select_option("quali")
            page.get_by_role("button", name="Optimise ERS").click()
            expect(page.get_by_text(re.compile("quali mode$"))).to_be_visible()
            page.get_by_label("Energy rules").select_option("2022-2025")
            page.get_by_role("button", name="Optimise ERS").click()
            expect(page.get_by_text(re.compile("2022.2025 rules · quali mode$"))).to_be_visible()
            no_missing(page)

        def ers_custom_rules():
            # New rules need the server to optimise: the demo turns the knobs off and says why.
            page.get_by_text("What if the rules were different?").click()
            expect(page.get_by_text("so these are off in the static demo")).to_be_visible()
            expect(page.get_by_role("slider", name="MGU-K power")).to_be_disabled()

        def upload():
            page.goto(root + "upload")
            expect(page.get_by_text(UPLOAD_OFF)).to_be_visible()
            href = page.get_by_role("link", name="Template").get_attribute("href")
            r = page.request.get(urllib.parse.urljoin(root, href))
            assert r.status == 200 and r.text().startswith("Distance,"), f"template {href}: {r.status}"

        def deep_links():
            r = page.goto(root + "tyres?circuit=Suzuka")
            assert r is not None and r.status == 200, f"/tyres answered {r and r.status}"
            expect(page.get_by_text("Top strategies", exact=True)).to_be_visible()
            expected_404["on"] = True
            try:
                r = page.goto(root + "coach/?year=2026&round=9&session=Q&driver=NOR&go=1")
                assert r is not None and r.status == 404, "an unknown path should get 404.html"
                expect(page.get_by_text("Where the time goes", exact=True)).to_be_visible()
            finally:
                expected_404["on"] = False

        def phone():
            small = browser.new_page(viewport={"width": 390, "height": 844})
            try:
                for path in ("", "tyres", "coach?year=2026&round=9&session=Q&driver=HAM&go=1"):
                    small.goto(root + path)
                    expect(small.get_by_text("Static demo:").first).to_be_visible()
                    small.wait_for_timeout(800)
                    over = small.evaluate("document.documentElement.scrollWidth - window.innerWidth")
                    assert over <= 0, f"/{path} is {over}px wider than the screen"
            finally:
                small.close()

        for name, fn in [
            ("home page", home), ("coach demo link", coach_demo), ("coach: every driver", coach_every_driver),
            ("coach: pole lap gets the next driver as reference", coach_pole),
            ("coach: unsaved comparison greyed out, its link says so", coach_not_saved),
            ("coach: unsaved season greyed out", coach_other_year),
            ("race demo link", race_demo), ("race comparison: every race", every_race),
            ("live mode at Sakhir", lambda: live("tyres")),
            ("live mode after the race demo", lambda: live("tyres?circuit=Silverstone&tab=race&ryear=2026&rround=9&go=1")),
            ("every circuit's plan", every_circuit), ("ERS demo link, other modes and rules", ers_demo),
            ("ERS: custom rules off, and it says so", ers_custom_rules), ("upload page", upload),
            ("deep links", deep_links), ("phone width", phone),
        ]:
            check(name, fn)
        browser.close()
    server.shutdown()

    for name, problem in results:
        print(f"{'PASS' if problem is None else 'FAIL'}  {name}{'' if problem is None else f': {problem}'}")
    for e in errors + bad:
        print("  !", e)
    failed = sum(p is not None for _, p in results)
    print(f"{len(results) - failed}/{len(results)} checks passed, {len(errors)} page errors, {len(bad)} failed demo files")
    return 1 if failed or errors or bad else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dist", type=Path, default=DIST)
    ap.add_argument("--base", default="/", help="path the build is served under (its DEMO_BASE)")
    ap.add_argument("--port", type=int, default=4173)
    a = ap.parse_args()
    sys.exit(run(a.dist.resolve(), a.base, a.port))
