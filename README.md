# PitWall AI: an AI race engineer for Formula 1

PitWall AI is a full-stack machine-learning web app. You load any F1 session from 2023–2026
(or upload your own laps), and it recommends:

- **Tyre strategy.** A gradient-boosted degradation model predicts how much each lap on a tyre costs. An exhaustive optimiser then finds the fastest 1–3 stop plan and the pit window, and answers "box now or stay out?" mid-race.
- **Braking and throttle technique.** It compares a lap with a reference corner by corner (braking point, apex speed, throttle pick-up, coasting) and uses **SHAP** to explain where the time goes.
- **ERS (hybrid energy) usage.** A physics model plus a **linear program** decides where to deploy and harvest battery energy under the 2022–25 or 2026 rules.

> Backend: Python, FastAPI, LightGBM, SHAP, SciPy/HiGHS · Frontend: React, TypeScript, Vite, Tailwind, Plotly · Data: [OpenF1](https://openf1.org)

![PitWall AI driving coach](docs/img/hero.png)

---

## Contents
- [What it does](#what-it-does)
- [How it works](#how-it-works)
- [Results](#results)
- [Screenshots](#screenshots)
- [Running it locally](#running-it-locally)
- [API](#api)
- [Project structure](#project-structure)
- [Limitations and honest notes](#limitations-and-honest-notes)
- [Ideas for future work](#ideas-for-future-work)

## What it does

| Page | Input | Output |
|---|---|---|
| **Tyre strategy** | circuit, race length, temperatures (or "load a real race") | degradation curves per compound, top strategies with pit windows, live "box / extend" call, comparison with what the top 10 actually did |
| **Upload stints** | CSV of your laps (lap, compound, tyre life, lap time) | your degradation vs typical (robust Theil–Sen slope), plus a strategy re-optimised with *your* degradation |
| **Driving coach** | any real lap, or your own telemetry CSV | gap trace, speed/throttle/brake overlay, track map coloured by time lost, ranked corner-by-corner tips with SHAP attributions |
| **ERS** | any real lap, or your own telemetry CSV | deploy/harvest plan along the lap, battery state of charge, track map, time gain vs a naive strategy |
| **Upload data** | CSV | format docs, templates, validation, plus export of any real lap in the upload format |

## How it works

```mermaid
flowchart LR
  subgraph Data
    O[OpenF1 REST API] -->|cached, throttled client| L[loader.py<br/>laps · stints · pits · weather<br/>race control · intervals · telemetry]
    M[MultiViewer circuits API] -->|corner positions| L
  end
  L --> B[build_dataset.py<br/>parquet per session]
  B --> F[features.py<br/>cleaning + fuel correction]
  F --> T[LightGBM tyre model<br/>monotone constraints]
  B --> C[corners.py<br/>per-corner features]
  C --> CM[LightGBM corner model<br/>+ TreeSHAP]
  T --> S[strategy.py<br/>exhaustive optimiser]
  L --> E[ers.py<br/>physics + linear program]
  S & CM & E --> API[FastAPI]
  API --> UI[React + Plotly UI]
```

### 1. Data pipeline
- **Source.** [OpenF1](https://openf1.org) publishes official timing and telemetry as a free REST API.
  (The popular FastF1 library now needs a paid F1TV account: F1's live-timing server answers 401 without one.)
  The client in [`backend/app/data/openf1.py`](backend/app/data/openf1.py) caches every response on disk and throttles itself to stay under the rate limit.
- **Per-lap table.** [`loader.py`](backend/app/data/loader.py) joins laps, stints (compound, tyre age), pit stops and weather.
  It turns race-control messages into a per-lap track status (SC/VSC/red flag) and detects deleted laps.
  It also adds the gap to the car ahead (dirty air).
- **Telemetry** is ~3.7 Hz car data merged with X/Y position. Distance is integrated from speed, and each lap is cut exactly at its start and end.
- **Cleaning** ([`features.py`](backend/app/data/features.py)) drops lap 1, in/out laps, SC/VSC/red-flag laps, deleted laps, wet laps and laps slower than 107% of the driver's median.

### 2. Tyre degradation model
- **Target.** Lap time is **fuel-corrected** (≈0.03 s per kg, fuel burned evenly). The target is the difference from that driver's own reference pace in that race (5th percentile), which removes car and driver speed.
  Fuel correction is necessary because fuel burn and tyre age rise together every lap. Without it, a tyre would look like it gets *faster*.
- **Model.** LightGBM with Huber loss (robust to leftover outliers). Features: compound, tyre age, circuit, season, track/air temperature, fresh/used set, gap to the car ahead, and race progress.
  Race progress lets the model absorb what a constant fuel correction misses, such as the track rubbering in, so that isn't blamed on the tyres.
  Hyperparameters (small trees, large leaves) were chosen with grouped cross-validation, because lap times are noisy.
- **Monotone constraints** bake in physics. Predicted lap time may only rise with tyre age, and may only fall as the gap to the car ahead grows.
  This stops noise from producing impossible curves that the optimiser would exploit.
- **Dirty air as a feature.** Following another car costs time that has nothing to do with the tyres. The model learns that effect, and the optimiser then plans in clean air.
- **Validation.** `GroupKFold` by race, because laps from one race are strongly correlated and random splits would leak.
  There is also a **temporal holdout** (train on earlier seasons, test on the latest one), which is how the model would be used.
  Errors are reported per lap and on 5-lap stint averages, which isolates the degradation *trend* from lap-to-lap noise.
- **Trust region.** Trees can't extrapolate, so each compound's stint length is capped at the 95th percentile seen in the data for that circuit.

### 3. Strategy optimiser
[`strategy.py`](backend/app/ml/strategy.py) evaluates **every** 0–3 stop plan, meaning all compound orders and all pit laps.
Each compound gets a cost table *C[start lap, stint length]* built from the model. It is 2-D because a lap on a given tyre costs a different amount early in the race than late on.
The optimiser enumerates every plan with numpy fancy indexing.
The total is the sum of predicted tyre losses plus pit losses measured from dry races at each circuit. It enforces the two-compound rule and stint caps.
It is exact for this cost model and runs in about a second.
- **Pit window:** the laps where stopping costs at most 0.5 s more than the optimum.
- **Live mode:** the current tyre's age carries into the first stint, and the optimiser answers *box this lap* or *extend N laps*.
- **Backtest:** recommendations for the latest season (made by a model that never saw it) compared with what the top-10 finishers actually did.

### 4. Driving coach
- Both laps are resampled onto a 5 m distance grid, and the user lap is rescaled to the reference lap's length.
- The lap is split at the midpoints between corners, and close corners such as chicanes are merged.
  For each corner: braking point, entry speed, minimum speed, throttle pick-up, full-throttle point, coasting distance, exit speed and segment time.
- **Corner model.** LightGBM trained on thousands of (qualifying lap, corner) pairs predicts the corner time lost from the *differences* to the reference lap.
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
- It reports the gain over a naive "deploy from the start of every straight" strategy, plus the marginal value of 100 kJ (useful to judge lift-and-coast).

## Results

All numbers are produced by `scripts/train_tyre_model.py` and `scripts/train_corner_model.py`, and stored in [`backend/models/metrics.json`](backend/models/metrics.json).

### Tyre degradation model
85 races, 2023–2026: 101,988 laps, of which 75,183 are clean green-flag dry laps.

| Model | MAE per lap | MAE, 5-lap stint average |
|---|---|---|
| **LightGBM** (monotone; dirty air + race progress) | **0.575 s** | **0.538 s** |
| Linear per compound (Huber) | 0.611 s | 0.577 s |
| Linear per circuit + compound (Huber) | 0.609 s | 0.572 s |

These are 5-fold `GroupKFold` scores grouped by race.
On the **temporal holdout** (train 2023–2025, test on all of 2026) LightGBM scores 0.644 s against 0.676 s for the best baseline, 5% better on a season with new technical rules.

![Model vs baselines](docs/img/tyre_model_mae.png)

**What the model learned** (partial dependence, averaged over the data):

![Learned effects](docs/img/tyre_learned_effects.png)

- **Dirty air** costs about 0.3 s/lap within 0.5 s of the car ahead and fades to nothing by about 3 s.
  Without this feature, traffic gets blamed on the tyres.
- **Tyre age** costs about 1.1 s over 30 laps.
  The race-progress curve shows a slow opening lap and drivers cruising at the end.
- **Compound matters less than you'd think.** It accounts for only 1.5% of split gain.
  Once race phase, fuel and dirty air are controlled for, the race-pace gap between soft, medium and hard is small.
  A separate model per compound did *worse* in cross-validation (0.580 s).
  In practice the compounds differ mostly in **how long they can run**, which the stint caps capture.
- **The loss function matters.** Swapping Huber for squared error raised MAE from 0.62 to 0.68 s, because lap times have heavy-tailed outliers.

### Strategy backtest
The model was trained on 2023–2025 only and then planned every 2026 race. Its plan is compared with what the top-10 finishers actually did.

| Races | n | Stop count correct | First stop within ±5 laps | First-stop error |
|---|---|---|---|---|
| All | 21 | 57% | 38% | 9.7 laps |
| Dry | 17 | 65% | 41% | 7.4 laps |
| Dry, nothing neutralised before the stops | 3 | 3 / 3 | 1 / 3 | 7.3 laps |

20 of the 21 races in 2026 had a safety car or VSC, and wet races force stops on laps 1–2, so most of the error comes from events a pre-race plan cannot know.
In dry races the model's first stop is a median **3 laps later** than the teams'.
That is consistent with the **undercut**: teams stop earlier than the tyre-optimal lap to gain track position, which a single-car tyre model doesn't capture (see future work).

### Corner model (driving coach)
25 qualifying sessions, 5,968 (lap, corner) samples, scored with `GroupKFold` by session.

| | MAE per corner | R² |
|---|---|---|
| **LightGBM** | **0.074 s** | 0.32 |
| Median baseline | 0.094 s | 0 |

![What drives corner time](docs/img/corner_shap.png)

Minimum-speed difference dominates, followed by entry and exit speed. That matches racing intuition: carrying speed through the apex is what pays.
R² is moderate because ~3.7 Hz sampling and an on/off brake signal blur the details, and because 2026 energy-deployment differences on the straights aren't observable.

### ERS example
For the 2026 British GP pole lap (ANT, 1:28.111) under 2026 rules in race mode, the optimised plan is worth **3.45 s** over no deployment and **2.46 s** over naive flat-out deployment.
It recovers 7.88 MJ (under the 8.5 MJ limit), 5.79 MJ of it by super-clipping at the end of straights.

## Screenshots

| Tyre strategy | Real race vs model |
|---|---|
| ![Tyre strategy](docs/img/screen_tyres.png) | ![Race comparison](docs/img/screen_race_compare.png) |
| **Driving coach** | **ERS** |
| ![Driving coach](docs/img/screen_coach.png) | ![ERS](docs/img/screen_ers.png) |

Screenshots are generated by [`backend/scripts/screenshots.py`](backend/scripts/screenshots.py), a Playwright script that also works as an end-to-end UI smoke test.

## Running it locally

**Requirements:** Python 3.11+ (developed on 3.12) and Node 18+.

```bash
# 1. Backend
cd backend
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 2. Data + models (the trained models are already in backend/models/, so this is optional)
python -m scripts.build_dataset laps --years 2023 2024 2025 2026     # ~25 min (91 races), cached and resumable
python -m scripts.build_dataset corners --years 2026 2025            # ~100 s per qualifying session
python -m scripts.train_tyre_model
python -m scripts.train_corner_model

# 3. Run the API  ->  http://127.0.0.1:8000/docs
uvicorn app.main:app --reload --port 8000

# 4. Frontend (new terminal)  ->  http://localhost:5173
cd frontend
npm install
npm run dev
```

On Windows, `powershell -ExecutionPolicy Bypass -File dev.ps1` starts both.
Tests: `cd backend && python -m pytest` (synthetic data, no network needed).

The first time you open a session it is downloaded from OpenF1 (5–20 s). After that it is served from the local cache.

## API

Interactive docs at `http://127.0.0.1:8000/docs`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/sessions/events?year=` | season calendar |
| GET | `/sessions/{year}/{round}` | sessions of a weekend |
| GET | `/sessions/{year}/{round}/{session}/drivers` · `/laps?driver=` | pickers |
| GET | `/sessions/{year}/{round}/{session}/telemetry.csv` | export a lap in the upload format |
| GET | `/tyres/meta` | circuits, measured pit losses, model metrics |
| POST | `/tyres/degradation` | degradation curves, stint caps, cliffs |
| POST | `/tyres/strategy` | optimal strategies, pit windows, live mode |
| GET | `/tyres/race/{year}/{round}` | real race: actual strategies vs recommendation |
| POST | `/tyres/stints` | upload stints → your degradation + personalised strategy |
| POST | `/telemetry/compare` · `/telemetry/compare-upload` | driving coach |
| POST | `/ers/optimise` · `/ers/optimise-upload` | ERS optimiser |
| GET/POST | `/upload/template/{kind}` · `/upload/validate` | CSV templates and validation |

## Project structure

```
backend/
  app/
    data/      openf1.py (API client) · loader.py (sessions, laps, telemetry) · features.py · uploads.py · schemas.py
    ml/        tyre_model.py · strategy.py · corners.py · corner_model.py · ers.py
    api/       sessions · tyres · telemetry · ers · upload  (FastAPI routers)
    main.py    app + CORS + /health
  scripts/     build_dataset.py · train_tyre_model.py · train_corner_model.py · screenshots.py
  models/      trained models, metrics.json, strategy_backtest.csv
  tests/       pytest suite (synthetic laps, strategy, ERS limits, uploads, API)
frontend/
  src/pages/   Home · TyreStrategy · DrivingCoach · Ers · Upload
  src/components/  SessionPicker · Chart (Plotly) · ui
docs/img/      figures generated by the training scripts
```

## Limitations and honest notes
- **ERS is simulated.** The plan is physically motivated, but the absolute seconds are estimates.
  The model ignores tyre grip limits on corner exits and treats the measured speed trace as fixed.
  The 2026 taper and battery window are approximations of the published rules, and they are configurable in `PRESETS`.
- **Telemetry resolution.** Car data is ~3.7 Hz and brake is on/off only, so braking points carry roughly ±10–20 m of uncertainty at high speed.
- **Fuel correction is a constant.** Real fuel loads and burn rates differ by car and race. The race-progress feature absorbs some of the error.
- **Tyre compounds** are SOFT/MEDIUM/HARD as labelled at each event. The underlying Pirelli C-number changes by track, and the circuit feature partly absorbs this.
- **Stint caps come from observed stints**, which reflect team choices as well as tyre limits (selection bias). A compound nobody ran long at a track will be capped short.
- **Lap-level noise is large.** About 0.75 s of within-stint standard deviation remains (traffic phases, pace management), which bounds any lap-time model.
  The 5-lap stint-average error is reported alongside to show how well the trend is captured.
- **Strategy backtests are tough by nature.** Real calls react to safety cars, traffic and rivals, while the model plans a clean race. The undercut also isn't modelled, hence the later first stops.
- **The data has gaps.** OpenF1 covers 2023 onwards; the corner model currently uses 25 qualifying sessions, and more can be added with the same command.
- **Data:** OpenF1 is unofficial and not associated with Formula 1. This project is for education and portfolio purposes.

## Ideas for future work
- Model the fuel effect jointly instead of fixing it, using across-stint variation to separate fuel from tyre age.
- Add team and car features, and Pirelli C-compound mapping per event.
- Monte-Carlo strategy simulation with safety-car probabilities per circuit.
- Undercut/overcut modelling against a specific rival using gap data.
- An LLM "race engineer radio" that turns the structured findings into short messages.
