# PitWall AI: an AI race engineer for Formula 1

[![CI](https://github.com/ariel54467/F1-Machine-Learning/actions/workflows/ci.yml/badge.svg)](https://github.com/ariel54467/F1-Machine-Learning/actions/workflows/ci.yml)
[![Demo](https://img.shields.io/badge/demo-try%20it%20in%20your%20browser-e10600)](https://ariel54467.github.io/F1-Machine-Learning/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

PitWall AI is a full-stack machine-learning web app with two sides.

**While you drive the EA SPORTS F1 game, it's your race engineer.** It reads the game's telemetry live and calls your pit stops, team orders, tyres, brakes, fuel and weather over the radio, with a voice.
Talk back ("box this lap for softs", "can we go to the end?", "what's the gap behind?") and it answers and changes the plan.
Add an Anthropic API key and it becomes an AI engineer (Claude) that you can talk to about anything in your race. [More below](#live-race-engineer).

![Talking to the live race engineer](docs/img/live_hero.png)
<sub>The live engineer during a simulated race (<a href="backend/scripts/fake_game.py"><code>scripts/fake_game.py</code></a>), answering the driver.</sub>

**For real Formula 1,** load any session from 2023–2026 (or upload your own laps), and it recommends:

- **Tyre strategy.** A gradient-boosted degradation model predicts how much each lap on a tyre costs. An exhaustive optimiser then finds the fastest 1–3 stop plan and the pit window, tests it against simulated safety cars, and answers "box now or stay out?" mid-race, including when a safety car comes out.
- **Braking and throttle technique.** It compares a lap with a reference corner by corner (braking point, apex speed, throttle pick-up, coasting) and uses **SHAP** to explain where the time goes.
- **ERS (hybrid energy) usage.** A physics model plus a **linear program** decides where to deploy and harvest battery energy under the 2022–25 or 2026 rules, or under rules you make up.

> Backend: Python, FastAPI, LightGBM, SHAP, SciPy/HiGHS, Claude API · Frontend: React, TypeScript, Vite, Tailwind, Plotly, Web Speech API · Data: [OpenF1](https://openf1.org) and the F1 game's UDP telemetry

**[Try the demo](https://ariel54467.github.io/F1-Machine-Learning/)** in your browser, no install needed. It replays saved results from the real models for a set of examples: every driver of the 2026 British GP qualifying in the coach, each circuit's tyre plan, the tyre page's live mode, and every 2026 race in the race comparison.
The live engineer needs the game (or the simulated race), so it isn't in the demo. [Run it locally](#running-it-locally) for that, to analyse any session, or to upload your own laps.

![PitWall AI driving coach](docs/img/hero.png)

---

## Contents
- [What it does](#what-it-does)
- [How it works](#how-it-works)
- [Results](#results)
- [Screenshots](#screenshots)
- [Running it locally](#running-it-locally)
- [Live race engineer](#live-race-engineer)
- [API](#api)
- [Project structure](#project-structure)
- [Limitations and honest notes](#limitations-and-honest-notes)
- [Ideas for future work](#ideas-for-future-work)
- [Contributing](#contributing)
- [License and disclaimer](#license-and-disclaimer)

## What it does

| Page | Input | Output |
|---|---|---|
| **Live engineer** | the EA SPORTS F1 game (F1 23/24/25) while you drive, over UDP | radio calls (with a voice) for the pit strategy, team orders and the title fight, tyres, brakes, fuel, damage and weather; an engineer you can talk to, who answers and changes the plan (an AI engineer with an Anthropic API key); every lap coached against your best; live gap to your best lap; every lap saved with all of the game's channels |
| **Tyre strategy** | circuit, race length, temperatures (or "load a real race") | degradation curves with uncertainty bands, top strategies (plans that differ only in compound order share a row), pit-window chart, safety-car simulation, live "box / extend" call with a "safety car now" button, comparison with what the top 10 actually did and what each of their strategies cost |
| **Upload stints** | CSV of your laps (lap, compound, tyre life, lap time) | your degradation vs typical (robust Theil–Sen slope), plus a strategy re-optimised with *your* degradation |
| **Driving coach** | any real lap, or your own telemetry CSV | gap trace, speed/throttle/brake overlay, track map coloured by time lost, how the gap builds up corner by corner, ranked tips with SHAP attributions; click a corner anywhere to zoom in on it |
| **ERS** | any real lap, or your own telemetry CSV | deploy/harvest plan along the lap next to the naive plan, battery state of charge, track map, time gain, and "what if the rules were different?" settings |
| **Upload data** | CSV | format docs, templates, validation, plus export of any real lap in the upload format |

Every page keeps its settings in the address bar, so a refresh or a shared link reopens the same analysis. The home page has one-click examples.

## How it works

```mermaid
flowchart LR
  subgraph Data
    O[OpenF1 REST API] -->|cached, throttled client| L[loader.py<br/>laps · stints · pits · weather<br/>race control · intervals · telemetry]
    M[MultiViewer circuits API] -->|corner positions| L
  end
  L --> B[build_dataset.py<br/>parquet per session]
  B --> F[features.py<br/>cleaning + fuel correction<br/>safety-car statistics]
  F --> T[LightGBM tyre model<br/>monotone + measured compound offsets]
  B --> C[corners.py<br/>per-corner features]
  C --> CM[LightGBM corner model<br/>+ TreeSHAP]
  T --> S[strategy.py<br/>exhaustive optimiser<br/>+ safety-car simulation]
  L --> E[ers.py<br/>physics + linear program]
  S & CM & E --> API[FastAPI]
  API --> UI[React + Plotly UI]
```

### 1. Data pipeline
- **Source.** [OpenF1](https://openf1.org) publishes official timing and telemetry as a free REST API.
  (The popular FastF1 library now needs a paid F1TV account: F1's live-timing server answers 401 without one.)
  The client in [`backend/app/data/openf1.py`](backend/app/data/openf1.py) caches every response on disk and throttles itself to stay under the rate limit.
- **Per-lap table.** [`loader.py`](backend/app/data/loader.py) joins laps, official sector times, stints (compound, tyre age), pit stops and weather.
  It turns race-control messages into a per-lap track status (SC/VSC/red flag) and detects deleted laps.
  It also adds the gap to the car ahead (dirty air).
- **Telemetry** is ~3.7 Hz car data. Positions come from a separate ~4 Hz feed and are interpolated in time to each car-data sample (taking the nearest position sample instead put the car a median 70 ms, several metres, out of place). Distance is integrated from speed, and each lap is cut exactly at its start and end.
- **Telemetry check.** OpenF1's car data sometimes has dropouts that make the integrated distance wrong by several percent: the 2026 Suzuka pole lap comes out **6.5% short**, which misaligns every lap compared with it.
  Each lap's distance is checked against the length of its X/Y path (on sound laps the two agree within ~0.7%).
  Laps more than 2% off are left out of training. If the session's fastest lap fails, the coach picks the fastest sound lap as the reference and says so. Otherwise the UI warns.
- **Cleaning** ([`features.py`](backend/app/data/features.py)) drops lap 1, in/out laps, SC/VSC/red-flag laps, deleted laps, wet laps and laps slower than 107% of the driver's median.

### 2. Tyre degradation model
- **Target.** Lap time is **fuel-corrected** (≈0.03 s per kg, fuel burned evenly). The target is the difference from that driver's own reference pace in that race (5th percentile), which removes car and driver speed.
  Fuel correction is necessary because fuel burn and tyre age rise together every lap. Without it, a tyre would look like it gets *faster*.
  A per-race check (below) puts the measured fuel-plus-track trend at −0.057 s/lap against −0.053 s/lap assumed, so the constant holds up.
- **Model.** LightGBM with Huber loss (robust to leftover outliers). Features: compound, tyre age, circuit, season, track/air temperature, fresh/used set, gap to the car ahead, and race progress.
  Race progress lets the model absorb what a constant fuel correction misses, such as the track rubbering in, so that isn't blamed on the tyres.
  Hyperparameters (small trees, large leaves) were chosen with grouped cross-validation, because lap times are noisy.
- **Measured compound offsets.** Compound choice is tangled up with race phase (softs at the start or end, hards in the middle), so the trees credited the compounds' pace difference to race progress and predicted new softs exactly as fast as new hards.
  A robust regression per race measures it directly: lap time = driver's own pace + compound offset + per-compound wear × tyre age + lap trend. Pit stops reset tyre age but not the lap count, which is what separates tyre wear from fuel burn.
  Over the 76 races where it can be measured, softs are 0.07 s and mediums 0.08 s faster than hards when new (median).
  These offsets are taken out of the target before training and added back when predicting.
- **Monotone constraints** bake in physics. Predicted lap time may only rise with tyre age, and may only fall as the gap to the car ahead grows.
  This stops noise from producing impossible curves that the optimiser would exploit.
- **Dirty air as a feature.** Following another car costs time that has nothing to do with the tyres. The model learns that effect, and the optimiser then plans in clean air.
- **Uncertainty bands.** Two quantile models (10th and 90th percentile) show where 80% of single laps fall around each curve.
- **Validation.** `GroupKFold` by race, because laps from one race are strongly correlated and random splits would leak.
  There is also a **temporal holdout** (train on earlier seasons, test on the latest one), which is how the model would be used.
  Errors are reported per lap and on 5-lap stint averages, which isolates the degradation *trend* from lap-to-lap noise.
- **Trust region.** Trees can't extrapolate, so each compound's stint length is capped at the 95th percentile seen in the data for that circuit.

### 3. Strategy optimiser
[`strategy.py`](backend/app/ml/strategy.py) evaluates **every** 0–3 stop plan, meaning all compound orders and all pit laps.
Each compound gets a cost table *C[start lap, stint length]* built from the model. It is 2-D because a lap on a given tyre costs a different amount early in the race than late on.
The optimiser enumerates every plan with numpy fancy indexing.
The total is the sum of predicted tyre losses plus pit losses measured from dry races at each circuit. It enforces the two-compound rule, stint caps and a minimum planned stint of 8 laps.
It is exact for this cost model and runs in well under a second.
- **Pit window:** the laps where stopping costs at most 0.5 s more than the optimum, also drawn as a curve of extra race time against pit lap.
- **Alternatives:** the list always includes the best plan for each number of stops, so the "1-stop vs 2-stop" trade-off is always visible. The advice explains it: an extra stop pays off if a safety car makes it cheap, and a stop fewer pays off where overtaking is hard.
- **Safety-car simulation.** From race-control data, the optimiser knows how often each circuit is neutralised: a lap-1 chance plus a per-lap chance after that. Each circuit has only 3–4 races, so both are blended with the all-track average.
  It also knows how long neutralisations last and what a stop under one really costs: **73%** of a green-flag stop in the first two laps of a safety car (77% under a VSC), and about the full amount after that, because by then the field has bunched up behind the safety car.
  Each plan then runs through 1,000 simulated races and reacts like a pit wall would: it boxes in the first two laps of a safety car if a stop is due and that pays.
  The page shows each plan's expected time, its 10–90% range, and how often it is fastest. The advice changes only when the expected difference is at least 0.5 s.
- **Live mode:** the current tyre's age carries into the first stint, and the optimiser answers *box this lap* or *extend N laps*. A lap slider replays the race, and a "safety car now" button makes this lap's stop cheap.
- **Real races:** each top-10 driver's actual strategy is scored by the model against the model's own plan, both raced through that race's real safety cars.
- **Backtest:** recommendations for the latest season (made by a model that never saw it) compared with what the top-10 finishers actually did.

### 4. Driving coach
- The default reference is the session's fastest lap. If that is the lap being analysed, the reference becomes the next fastest driver's best lap, so a pole lap shows where it gained and where it still lost time.
- Both laps are resampled onto a 5 m distance grid. The reference lap's length is snapped to a whole number of grid steps, so the grid ends exactly on the finish line and the lap time is complete.
- **Alignment.** The lap is stretched to the reference lap's length. For real laps it is also pinned at the official **sector lines**, with each sector stretched separately: official timing is the most precise position information available.
  Measured against official sector times on held-out sector lines, this cuts the alignment error (see Results). Matching laps by X/Y position was tried as well and is worse: the position feed's own errors are larger than the drift it would correct.
- The lap is split at the midpoints between corners, and close corners such as chicanes are merged.
  For each corner: braking point, entry speed, minimum speed, throttle pick-up, full-throttle point, coasting distance, exit speed and segment time.
- **Braking point between samples.** At 3.7 Hz the on/off brake flag only says that braking began somewhere in a ~20 m gap.
  Speed is sampled at the same moments, and under roughly constant deceleration speed squared falls in a straight line with distance. So the lines through v² before and after that gap cross where braking began.
  On laps simulated and sampled like OpenF1's, the error drops from 5.6 m to 0.3 m (braking from 300 km/h).
- **Corners without a slow point.** Some corner markers have no dip in speed of their own: corners taken flat, or ones on the exit of the corner before. Those are flagged, and their tips say "carry more speed *through* the corner" rather than claiming an apex.
- **Corner model.** LightGBM trained on 22,000 (qualifying lap, corner) pairs predicts the corner time lost from the *differences* to the reference lap.
- **SHAP attribution.** TreeSHAP runs with the reference lap as the single background point, so the attributions add up *exactly* to f(your lap) − f(reference).
  Output reads like "T4: −0.18 s, 60% braking 14 m early, 40% lower apex speed".
  Without a trained model, the coach falls back to rule-based tips.

### 5. ERS optimiser (simulation)
Real ERS data is not public, so [`ers.py`](backend/app/ml/ers.py) solves the problem from first principles:
- **Value of energy per 20 m bin.** One joule of extra kinetic energy at speed *v* gives Δv = E/(m·v). That saves ds·Δv/v² on every following bin until the next lift.
  The benefit decays through extra drag (2·k·v·Δv) and because the engine's force P/v falls as speed rises. The result: energy is worth most on slow-corner exits.
- **Linear program** (SciPy/HiGHS) over deploy and harvest power per bin, subject to the MGU-K power limit, per-lap harvest/deploy limits and the battery window *at every point of the lap*.
  In race mode the lap is energy-neutral. The 2026 rules add the high-speed deployment taper.
- Under the 2026 rules the LP rediscovers **"super-clipping"** by itself: harvesting at full throttle at the end of long straights, where speed is high and energy is cheap.
- It reports the gain over a naive "deploy from the start of every straight" strategy (drawn alongside the optimised plan), plus the marginal value of 100 kJ (useful to judge lift-and-coast).
- **What if?** MGU-K power, harvest limit, battery size and the deploy taper can all be changed on the page to explore other rules.

## Results

All numbers are produced by `scripts/train_tyre_model.py` and `scripts/train_corner_model.py`, and stored in [`backend/models/metrics.json`](backend/models/metrics.json).

### Tyre degradation model
85 races, 2023–2026: 101,988 laps, of which 75,183 are clean green-flag dry laps.

| Model | MAE per lap | MAE, 5-lap stint average | Holdout 2026 (per lap) |
|---|---|---|---|
| **LightGBM + measured compound offsets** (used) | **0.575 s** | 0.539 s | **0.639 s** |
| LightGBM (monotone; dirty air + race progress) | 0.575 s | 0.538 s | 0.644 s |
| Linear per compound (Huber) | 0.611 s | 0.577 s | 0.676 s |
| Linear per circuit + compound (Huber) | 0.609 s | 0.572 s | 0.682 s |

The first two columns are 5-fold `GroupKFold` scores grouped by race.
The **temporal holdout** trains on 2023–2025 and tests on all of 2026, a season with new technical rules.
Measured compound offsets were adopted because they match the trees in cross-validation and do better on the unseen season.
On compound pace itself, the honest result is that 2026 is different: there, softs were *slower* than hards when new (+0.16 s, median of 12 races), the opposite of 2023–25. Neither model can predict that from history.

![Model vs baselines](docs/img/tyre_model_mae.png)

**What the model learned** (partial dependence, averaged over the data):

![Learned effects](docs/img/tyre_learned_effects.png)

- **Dirty air** costs about 0.3 s/lap within 0.5 s of the car ahead and fades to nothing by about 3 s.
  Without this feature, traffic gets blamed on the tyres.
- **Tyre age** costs about 1.1 s over 30 laps.
  The race-progress curve shows a slow opening lap and drivers cruising at the end.
- **Compound matters less than you'd think.** Measured directly, new softs are only 0.07 s/lap faster than new hards, and the race-to-race spread is larger than that.
  Degradation differs a little more (soft 0.053, medium 0.051, hard 0.044 s per lap of tyre age).
  In practice the compounds differ mostly in **how long they can run**, which the stint caps capture.
- **The loss function matters.** Swapping Huber for squared error raised MAE from 0.62 to 0.68 s, because lap times have heavy-tailed outliers.

### Strategy backtest
The model was trained on 2023–2025 only and then planned every 2026 race. Its plan is compared with what the top-10 finishers actually did.

| Races | n | Stop count correct | First stop within ±5 laps | First-stop error |
|---|---|---|---|---|
| All | 21 | 57% | 38% | 9.3 laps |
| Dry | 17 | 65% | 41% | 6.9 laps |
| Dry, nothing neutralised before the stops | 3 | 3 / 3 | 1 / 3 | 7.3 laps |

20 of the 21 races in 2026 had a safety car or VSC, and wet races force stops on laps 1–2, so most of the error comes from events a pre-race plan cannot know.
In dry races the model's first stop is a median **3 laps later** than the teams'.

That is consistent with the **undercut**: teams stop earlier than the tyre-optimal lap to gain track position. This was modelled and tested, then left switched off.
The test charged a stop in proportion to how worn its tyres are against a *new* tyre on the same lap, which is what a rival who stops a lap earlier gains. The weight was calibrated on 2025 with a model that never saw 2025.
On 2026 it does get first stops closer to the teams' (stop count 65% → 71%, within ±5 laps 41% → 53%). But on 17 races that is one or two races' worth of evidence.
It also bends plan shapes: penalising every stop squeezed middle stints down to the minimum length, and penalising only the first stop gave Silverstone a 9-lap opening stint.
The training script now ships it only if it improves the backtest *and* produces no more short-stint plans across the 24 circuits than without it. Today it fails the second test.

**Safety cars**, measured over all races: 71% of races have at least one safety car, VSC or red flag. Lap 1 alone carries a 23% chance, and every lap after it 1.8%. 49% of neutralisations are VSCs.

### Corner model (driving coach)
90 qualifying sessions, 22,361 (lap, corner) samples, scored with `GroupKFold` by session.

| | MAE per corner | R² |
|---|---|---|
| **LightGBM** | **0.048 s** | **0.53** |
| Median baseline | 0.075 s | 0 |

On exactly the same laps and target, the previous feature pipeline scores 0.049 s and R² 0.50.
Two feature changes were tried and evaluated separately:
- **Refined braking point:** improved both MAE and R², so it is used.
- **Measuring minimum speed at a detected apex instead of near the corner marker:** lowered MAE but also R², so it isn't. Apex detection only flags corners without a slow point.

The previous model was trained on 25 sessions and scored 0.074 s and R² 0.32. Most of the gain since comes from 3.6× more data and cleaner targets (aligned laps, broken telemetry removed).

![What drives corner time](docs/img/corner_shap.png)

Minimum-speed difference dominates, followed by entry and exit speed. That matches racing intuition: carrying speed through the apex is what pays.
R² is moderate because ~3.7 Hz sampling blurs the details, and because 2026 energy-deployment differences on the straights aren't observable.

**Lap alignment**, measured against official sector times. Each lap is aligned using at most the *other* sector line, then checked at the held-out one, over 3,210 held-out sector lines:

| | Median error | 90th percentile | Mean |
|---|---|---|---|
| Stretch to the reference's length | 31 ms | 93 ms | 105 ms |
| **+ pinned at the official sector line** (used) | **26 ms** | **82 ms** | **99 ms** |

Matching by X/Y position scored worse on a test session (mean 58 ms, against 28 ms for stretching).

### ERS example
For the 2026 British GP pole lap (ANT, 1:28.111) under 2026 rules in race mode, the optimised plan is worth **3.45 s** over no deployment and **2.46 s** over naive flat-out deployment.
It recovers 7.88 MJ (under the 8.5 MJ limit), 5.79 MJ of it by super-clipping at the end of straights.

## Screenshots

| Tyre strategy | Real race vs model |
|---|---|
| ![Tyre strategy](docs/img/screen_tyres.png) | ![Race comparison](docs/img/screen_race_compare.png) |
| **Driving coach** | **ERS** |
| ![Driving coach](docs/img/screen_coach.png) | ![ERS](docs/img/screen_ers.png) |

The whole [Live engineer page](docs/img/screen_live.png) during a simulated race: the radio, the strategy (here with the driver's own call), the team, tyre and brake temperatures, and this lap against your best.

Screenshots are generated by [`backend/scripts/screenshots.py`](backend/scripts/screenshots.py), a Playwright script that also works as an end-to-end UI smoke test.
It opens each view through its shareable link, fails on any JavaScript or console error, and `--out <folder>` keeps a smoke run from overwriting `docs/img`.
It uses Playwright's Chromium if installed and otherwise falls back to Edge or Chrome.

## Running it locally

**Requirements:** Python 3.11+ (developed on 3.12) and Node 18+.

On Windows, one command sets everything up on the first run (a virtual environment, Python and Node packages), then starts both servers and opens the app:

```
powershell -ExecutionPolicy Bypass -File dev.ps1        # add -NoBrowser to skip opening a tab
```

By hand, on any OS:

```bash
# 1. Backend
cd backend
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 2. Data + models (the trained models are already in backend/models/, so this is optional)
python -m scripts.build_dataset laps --years 2023 2024 2025 2026      # ~35 min (91 races), cached and resumable
python -m scripts.build_dataset corners --years 2026 2025 2024 2023   # ~3.5 h (90 qualifying sessions, rate-limited)
python -m scripts.train_tyre_model                                    # ~7 min
python -m scripts.train_corner_model                                  # ~1 min

# 3. Run the API  ->  http://127.0.0.1:8000/docs
uvicorn app.main:app --reload --port 8000

# 4. Frontend (new terminal)  ->  http://localhost:5173
cd frontend
npm install
npm run dev
```

If Windows refuses a port ("an attempt was made to access a socket in a way forbidden by its access permissions"), Hyper-V or WSL has reserved it: `netsh interface ipv4 show excludedportrange protocol=tcp` lists the reserved ranges.
`dev.ps1` handles this by itself, moving each server to the next port that works. By hand, start uvicorn with another `--port`, and set `PITWALL_API_PORT` to that port before `npm run dev` (`PITWALL_WEB_PORT` moves the website off 5173 the same way).

The first time you open a session it is downloaded from OpenF1 (5–25 s; the page shows what is being downloaded). After that it is served from the local cache.
When the server starts, it downloads the latest race weekend in the background (`PITWALL_WARM=0` turns that off).

**One server, or Docker.** `npm run build` in `frontend/`, then `uvicorn app.server:app` in `backend/` serves the website at `/` and the API at `/api` from one process.
The [`Dockerfile`](Dockerfile) packages exactly that (`docker build -t pitwall-ai .` then `docker run -p 8000:8000 pitwall-ai`), and it honours `$PORT` for hosting platforms.

**Tests:** `cd backend && python -m pytest` (synthetic data, no network needed). [GitHub Actions](.github/workflows/ci.yml) runs them on every push, together with the frontend typecheck and build.

**Static demo.** `npm run build:demo` in `frontend/` builds a copy of the site that needs no server: instead of calling the API, it reads saved answers from [`frontend/demo/`](frontend/demo/), and anything not saved says so.
`python -m scripts.build_demo` (in `backend/`) records those answers from the real API, about 5 minutes with the OpenF1 cache. Re-run it after retraining a model or changing an endpoint.
`python -m scripts.check_demo` then clicks through the built demo in a browser: every one-click example, every saved driver, circuit and race, live mode, and the "not in this demo" messages.
On every push to `main`, [a workflow](.github/workflows/pages.yml) builds the demo, runs that check, and publishes it to GitHub Pages. To turn it on once, go to the repository's Settings → Pages and set the source to "GitHub Actions".

## Live race engineer

Open **Live engineer** while the game runs, and it acts as your pit wall. The server listens for the game's UDP telemetry, so no other app is needed in between.

![The Live engineer page during a simulated race](docs/img/screen_live.png)

**Connect the game.** In Settings → Telemetry Settings, set UDP Telemetry on, Broadcast Mode off, IP `127.0.0.1` (or this PC's IP for a console), port `20777`, send rate 20–60 Hz, and the newest UDP format. Then drive.
No game to hand? `python -m scripts.fake_game --speed 8` (in `backend/`) sends a made-up race in the F1 25 format. It includes a teammate battle, a safety car, lock-ups, tyre wear and rain in the forecast.

**What the engineer does**
- **Strategy, re-planned every lap and at every safety car.** It runs the same optimiser as the Tyre strategy page, but from where you are: laps done, your tyres and compounds used, and whether a safety car is out (a stop then costs less).
  Your degradation is measured from your own green-flag laps, fuel-corrected with the fuel the game says is on board.
  The game's tyre wear % caps how long each set can run: the plan ends a stint before the worst tyre reaches 75%, using the wear rate you're actually seeing.
  The minimum stint scales with race length, so shorter game races work too.
  The calls: "Plan: box on lap 9 for HARD", "Box this lap", "Box, box" in the last quarter of the lap, plan changes with the reason, "stay out to the flag".
- **Team strategy.** The game says who your teammate is, where every car is, and their gaps, tyres, stops and lap times.
  The pit wall gives team orders by priority (Constructors', your title, or your teammate's title):
  - let a quicker teammate through to attack the car ahead
  - hold position when both cars are in the points and nobody is near
  - defend to protect your teammate's place
  - stay out a lap rather than wait behind your teammate in the box when that's cheaper (about 4 s)
  - cover the undercut when the car behind pits

  The game doesn't send championship standings, so you enter them once on the page. The engineer then works out the points as they stand, and the drivers' and constructors' gaps to the rivals you pick.
- **Coaching after every lap**, against your best lap of the session. It uses the Driving coach's corner-by-corner SHAP analysis, plus what only the game's data shows:
  - lock-ups (front wheel slip under braking)
  - wheelspin (rear slip on the throttle)
  - running off track (two wheels on grass or gravel)
  - braking too softly (analog brake pressure)
  - tyres overheating or cold (core temperatures), and brakes overheating

  It also adds up your best corners into an ideal lap. Click any lap in the table for the full corner-by-corner view.
- **Race control.** It calls safety cars and VSCs, yellow and blue flags, penalties and track-limit warnings, retirements, the fastest lap, rain in the forecast (and slicks in the wet), wing damage, fuel margin, battery, and drivers in DRS range with their tyres.

**The engineer's voice.** Calls come over the radio, read out by the browser's speech synthesis between radio beeps. Choose urgent calls only, key calls (urgent and advice, the default) or everything.
Urgent calls cut in, routine ones are skipped when the radio is busy, and stale ones are dropped. You can pick the voice, speed and volume; Microsoft Edge's "Natural" voices sound the most human.
Keep the tab open behind the game: the radio feed is polled from a web worker, so the voice keeps up even when the browser slows a hidden tab's timers. Browsers only allow sound after one click on the page.

**Talk to the engineer.** Press **Talk** (or hold `T` on the page), say what you want, and the engineer answers on the radio. You can also type, or switch on **Open mic** to talk without pressing anything.
The browser turns your voice into text: Chrome and Edge do this through their own online speech service (Google's or Microsoft's); Firefox can't, so type there.
While you talk the engineer stops and waits, like a real radio channel. An urgent call it was making is said again afterwards. With an open mic, lines that match what the engineer just said are ignored, so it doesn't answer its own voice coming out of speakers.
- **The AI engineer** answers when an Anthropic API key is set. It is Claude, given the whole race as the pit wall sees it with every line you say: the plan and plan B, gaps, tyres and temperatures, pace, fuel, weather, damage, the running order, the team and the championship, and the calls made since you last spoke.
  It remembers the conversation through the session ("and the car behind?"), and talks about anything: the race, your driving, the title fight.
  It can also change things for you: the pit plan ("box this lap", "softs next", "can we go to the end?", "let's go long", "stay out", "back to the plan") and the radio ("quiet please", "no more coaching").
  Plan changes go through the strategy model, which re-plans around your wish and says when it can't be done (for example, the tyres won't last to the flag). The engineer may tell you a wish is a bad idea, but it's your race.
  Your wishes hold until your next stop. The Strategy card marks the plan as **your call**.
- **Without a key, a basic engineer** understands the usual lines in plain words: the plan changes above, questions about the gap, tyres, pace, fuel, weather or team, "say again", and the radio commands.

To switch the AI engineer on, get an API key at [console.anthropic.com](https://console.anthropic.com/). It's paid per use; a race of talking usually costs well under a dollar with the default model. Then run this once in PowerShell, open a new PowerShell window, and start `dev.ps1` again:
```powershell
setx ANTHROPIC_API_KEY "your-key"
```
With the AI on, your words and the race state are sent to Anthropic's API.

Optional settings (environment variables):
- `PITWALL_AI_MODEL`: default `claude-opus-5-5`. `claude-haiku-5-5` answers faster and costs far less.
- `PITWALL_AI_EFFORT`: default `low`, for quick replies.
- `PITWALL_AI=off`: use the basic engineer even with a key.

If the API can't be reached, the basic engineer answers instead, and the page says so.

**Ask from the page or your wheel.** Quick-question buttons ask for the plan, the gaps ahead and behind, tyres, pace, fuel and battery, weather, the team picture, a repeat of the last call, or quiet (urgent calls only). To ask while you drive, map spare wheel buttons to **UDP Action 1–9** in the game's controls settings, in that order, and **UDP Action 10** to push to talk. The game sends those presses with the telemetry and the engineer answers on the radio. Allow the microphone on the page once (press Talk) before relying on the wheel button.

**Pit board view** shows the essentials in big type (lap, position, gaps, delta, the box call, the last call, tyre wear) for a second screen or a tablet next to the wheel.
Every lap is also saved to `backend/data/game/` as a CSV. Besides the columns the other pages read, it keeps every channel of your car: brake pressure, steering, RPM, DRS, tyre surface and core temperatures, brake temperatures, tyre pressures, the surface under each wheel, wheel slip, g-forces, battery and fuel.
`python -m scripts.record_game` still records the same files without the web app.

## API

Interactive docs at `http://127.0.0.1:8000/docs`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/sessions/events?year=` | season calendar |
| GET | `/sessions/{year}/{round}` | sessions of a weekend |
| GET | `/sessions/{year}/{round}/{session}/drivers` · `/laps?driver=` | pickers |
| GET | `/sessions/{year}/{round}/{session}/telemetry.csv` | export a lap in the upload format |
| GET | `/tyres/meta` | circuits, measured pit losses, safety-car rates, model metrics |
| POST | `/tyres/degradation` | degradation curves, uncertainty bands, stint caps, cliffs |
| POST | `/tyres/strategy` | optimal strategies, pit windows, safety-car simulation, live mode (`current`, with `sc_now`) |
| GET | `/tyres/race/{year}/{round}` | real race: actual strategies and their model cost vs recommendation |
| POST | `/tyres/stints` | upload stints → your degradation + personalised strategy |
| POST | `/telemetry/compare` · `/telemetry/compare-upload` | driving coach |
| POST | `/ers/optimise` · `/ers/optimise-upload` | ERS optimiser (optional `overrides` for "what if" rules) |
| GET/POST | `/upload/template/{kind}` · `/upload/validate` | CSV templates and validation |
| POST | `/live/start` · `/live/stop` | listen to the F1 game's UDP telemetry (port, default 20777) |
| GET | `/live/state?since=` · `/live/trace` · `/live/laps/{n}` | live engineer: car, cars, strategy, laps and radio messages · current lap vs best · one lap vs your best |
| GET/PUT | `/live/team` | who the team races for, and the championship standings |
| GET · POST | `/live/radio?since=` · `/live/ask` | radio messages only (the voice's feed) · ask the engineer (plan, gaps, tyres, pace, fuel, weather, team, repeat, quiet, talk) |
| POST | `/live/say` | talk to the engineer in your own words (`text`, `source`: voice, typed or open_mic): what you said and its reply, both also on the radio |
| GET | `/health` · `/metrics` · `/status` | models present · headline accuracy · what is being downloaded from OpenF1 |

If OpenF1 is down or rate-limiting, endpoints answer 503 with a plain message instead of a misleading 404.

## Project structure

```
backend/
  app/
    data/      openf1.py (API client) · loader.py (sessions, laps, telemetry) · features.py · uploads.py · schemas.py
    ml/        tyre_model.py · strategy.py · corners.py · corner_model.py · ers.py
    live/      game.py (the F1 game's UDP packets) · engineer.py (radio calls, strategy, coaching) · team.py
               (team orders, points) · coach.py (game laps: lock-ups, wheelspin, temperatures) · answers.py (what
               the engineer answers when you ask, and the wheel's UDP Action buttons) · talk.py (talking to the
               engineer: the AI engineer with Claude, and the basic one) · service.py (listener)
    api/       sessions · tyres · telemetry · ers · upload · live  (FastAPI routers)
    main.py    app + CORS + /health, /metrics, /status
    server.py  production: API under /api + the built website, one process
  scripts/     build_dataset.py · train_tyre_model.py · train_corner_model.py · screenshots.py
               record_game.py (record the F1 game) · fake_game.py (a made-up race to try the live engineer)
               build_demo.py · check_demo.py (record and check the static demo)
  models/      trained models, metrics.json, strategy_backtest.csv
  tests/       pytest suite (synthetic laps, strategy, safety cars, corner features, ERS limits, uploads, API)
frontend/
  src/pages/   Home · Live · TyreStrategy · DrivingCoach · Ers · Upload  (each loaded on first visit)
  src/components/  SessionPicker · Chart (Plotly, loaded lazily) · ui
  src/lib/     api.ts (API client, and the static demo's saved answers) · urlState.ts (settings in the address bar)
               radio.ts (the engineer's voice: queue, radio beeps, voices) · radioWorker.ts (the radio feed)
               mic.ts (your voice: push to talk and open mic, with the browser's speech recognition)
  demo/        saved API answers for the static demo (written by build_demo.py)
docs/img/      figures generated by the training scripts and screenshots.py
Dockerfile · .github/workflows/ci.yml, pages.yml (demo site) · dev.ps1
```

## Limitations and honest notes
- **ERS is simulated.** The plan is physically motivated, but the absolute seconds are estimates.
  The model ignores tyre grip limits on corner exits and treats the measured speed trace as fixed.
  The 2026 taper and battery window are approximations of the published rules, and they are configurable in `PRESETS` and on the page.
- **Telemetry resolution.** Car data is ~3.7 Hz. Braking points are refined from the speed trace, but throttle pick-up and full-throttle points still carry roughly ±10–20 m of uncertainty at high speed.
- **Corner markers aren't apexes.** Corner positions come from MultiViewer and can sit tens of metres from a corner's slowest point, especially where one corner flows into the next.
  Minimum speed is measured within 60 m of the marker. Corners without a real slow point are flagged (`*` in the corner table) and their tips worded accordingly, but their numbers are less meaningful.
- **Fuel correction is a constant.** Real fuel loads and burn rates differ by car and race. The per-race check shows the constant is close on average, and the race-progress feature absorbs some of the rest.
- **Tyre compounds** are SOFT/MEDIUM/HARD as labelled at each event. The underlying Pirelli C-number changes by track, and the circuit feature partly absorbs this.
  Compound pace also changes between seasons: in 2026 softs were slower than hards when new, unlike 2023–25.
- **Stint caps come from observed stints**, which reflect team choices as well as tyre limits (selection bias). A compound nobody ran long at a track will be capped short.
- **Lap-level noise is large.** About 0.75 s of within-stint standard deviation remains (traffic phases, pace management), which bounds any lap-time model.
  The 5-lap stint-average error is reported alongside to show how well the trend is captured.
- **Strategy backtests are tough by nature.** Real calls react to safety cars, traffic and rivals. The safety-car simulation covers the first, but the undercut is still not part of the plan (see Results), hence the later first stops.
- **A stop under a safety car is cheaper only briefly.** The measured saving (27% of the pit loss under a safety car) is smaller than the common rule of thumb of half, because it is only available in the first laps.
- **The data has gaps.** OpenF1 covers 2023 onwards. Its car data has dropouts in some sessions (detected and skipped, see the telemetry check), and 2025 Baku qualifying has no lap data.
- **Engineering note.** On Windows, SciPy's bundled HiGHS solver crashes the process when a thread that has run a solve exits. Web-server worker pools do exactly that, so every ERS solve runs on one long-lived thread (`ers.py`).
- **The live engineer models a game with a model of real F1.** The tyre model learned real races, and your measured degradation and the game's tyre wear adjust it to your car and settings.
  It still can't know the game's exact tyre physics. The 75% wear limit, the stacking cost and the temperature windows are rules of thumb (constants in `app/live/`).
  Team orders are advice to you: the game's AI teammate doesn't hear them.
  The AI engineer only knows what the race state tells it, and is told not to invent figures, but it can still get things wrong. The plan it sets is checked by the strategy model.
  Corners on game laps are found from the speed trace, so C1, C2… can differ from a circuit's official turn numbers.
- **Data:** OpenF1 is unofficial and not associated with Formula 1. This project is for education and portfolio purposes.

## Ideas for future work
- Model the undercut against a specific rival using gap data, instead of a penalty that bends plan shapes.
- Add team and car features, and Pirelli C-compound mapping per event (2026 compound pace didn't carry over from earlier seasons).
- Reactive strategy under safety cars beyond the first two laps, e.g. extra opportunistic stops.
- Compare live game laps with a real F1 lap at the same circuit, and use the game's extra channels (temperatures, slip) in the Driving coach for uploaded laps too.
- A packaged Windows app, so the live engineer runs without installing Python or Node.
- Speech recognition that runs on your PC (for example Whisper), so your voice never leaves it.
- Let the AI engineer use the corner-by-corner coaching, so it can answer "where am I losing time?" in detail.

## Contributing

Bug reports, ideas and pull requests are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).
If the live engineer gets something wrong in your race, [open an issue](https://github.com/ariel54467/F1-Machine-Learning/issues/new/choose): the form asks for what helps most (the game, your telemetry settings and what the engineer said).

## License and disclaimer

[MIT](LICENSE).

PitWall AI is an independent fan project. It isn't affiliated with, or endorsed by, Formula 1, the FIA, Electronic Arts or Codemasters.
F1 and FORMULA 1 are trademarks of Formula One Licensing B.V., and EA SPORTS is a trademark of Electronic Arts Inc.; they're used here only to say what the app works with.
Race data comes from [OpenF1](https://openf1.org), which is unofficial and not associated with Formula 1.
