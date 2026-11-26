"""Train and evaluate the tyre-degradation model, calibrate and backtest the strategy optimiser, save everything.

    python -m scripts.train_tyre_model [--figures-only]

Steps
1. Load raw laps -> clean -> modelling table (app/data/features.py).
2. GroupKFold-by-race cross-validation: LightGBM, LightGBM with measured compound offsets, and
   two linear baselines.
3. Temporal holdout: train on earlier seasons, test on the latest one (the realistic use case),
   plus a check of the predicted compound offsets against those measured in the unseen season.
   The offsets variant is used only if it is at least as accurate per lap AND closer on offsets.
4. Strategy: the undercut weight is calibrated on the second-to-last season with a model that
   never saw it. Then the latest season is backtested with a model that never saw it (plain
   plan / with undercut pressure / safety-car aware): does the recommended number of stops and
   first pit lap match what the top-10 finishers actually did? The undercut weight ships only
   if it improves that backtest.
5. Fit the final model on all data (with safety-car statistics, the undercut weight and the
   uncertainty-band models) and save the artifact, metrics.json and figures.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import MODELS_DIR, PROCESSED_DIR, RAW_LAPS_DIR  # noqa: E402
from app.data import features  # noqa: E402
from app.data.features import TYRE_FEATURES  # noqa: E402
from app.data.schemas import StrategyRequest  # noqa: E402
from app.ml import tyre_model as T  # noqa: E402

DOCS_IMG = Path(__file__).resolve().parents[2] / "docs" / "img"
UNDERCUT_GRID = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0)
# Shortest stint a plan may contain. With undercut pressure on and a 3-lap minimum, the optimiser
# learned to dodge the penalty with dummy 5-lap stints (6% of 2026 plans); 8 laps keeps plans realistic.
PLANNED_MIN_STINT = 8


def load_raw() -> pd.DataFrame:
    files = sorted(RAW_LAPS_DIR.glob("*.parquet"))
    if not files:
        sys.exit("No raw laps found. Run: python -m scripts.build_dataset laps")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def make_tyre_model(table: pd.DataFrame, raw: pd.DataFrame, categories: dict, use_offsets: bool,
                    undercut: float = 0.0, quantiles: bool = False) -> T.TyreModel:
    offsets = T.compound_offsets(table) if use_offsets else {}
    model = T.fit_lgbm(table, categories, offsets)
    pit = features.pit_loss_by_circuit(raw).set_index("Circuit")["PitLoss"].to_dict()
    circ = features.race_summary(raw).set_index("Circuit")[["TotalLaps", "TrackTemp", "AirTemp"]]
    circ = {k: {kk: (int(vv) if kk == "TotalLaps" else round(float(vv), 1)) for kk, vv in v.items()}
            for k, v in circ.to_dict(orient="index").items()}
    tm = T.TyreModel(model, categories, T.observed_max_life(table), pit, circ)
    tm.offsets = offsets
    tm.undercut = undercut
    tm.min_stint = PLANNED_MIN_STINT
    tm.sc_stats = {**features.safety_car_stats(raw), "cheap": features.pit_loss_neutralised(raw, pit),
                   "cheap_laps": features.CHEAP_STOP_LAPS}
    if quantiles:   # where 80% of single laps fall, for the uncertainty bands on the curves
        tm.quantile_models = {q: T.fit_lgbm(table, categories, offsets, objective="quantile", alpha=q) for q in (0.1, 0.9)}
    return tm


def offset_check(tm: T.TyreModel, table_test: pd.DataFrame) -> dict:
    """Compound offsets measured in unseen races vs what the model predicts for those races."""
    meas = T.measure_compounds(table_test)
    races = table_test.groupby("RaceId").agg(Circuit=("Circuit", "first"), Season=("Season", "first"),
                                             TrackTemp=("TrackTemp", "median"), AirTemp=("AirTemp", "median"))
    out = {}
    for c in ("SOFT", "MEDIUM"):
        col = f"off_{c}"
        if col not in meas:
            continue
        m = meas[["RaceId", col]].dropna()
        pred = np.array([tm.curve(races.loc[r.RaceId, "Circuit"], c, int(races.loc[r.RaceId, "Season"]),
                                  races.loc[r.RaceId, "TrackTemp"], races.loc[r.RaceId, "AirTemp"], 1)[0]
                         - tm.curve(races.loc[r.RaceId, "Circuit"], "HARD", int(races.loc[r.RaceId, "Season"]),
                                    races.loc[r.RaceId, "TrackTemp"], races.loc[r.RaceId, "AirTemp"], 1)[0]
                         for r in m.itertuples()])
        v = m[col].to_numpy()
        out[c] = {"races": int(len(m)), "measured_median": round(float(np.median(v)), 3),
                  "predicted_median": round(float(np.median(pred)), 3),
                  "median_abs_error": round(float(np.median(np.abs(pred - v))), 3)}
    return out


def backtest(tm: T.TyreModel, raw_season: pd.DataFrame, undercut: float | None = None, use_sim: bool = False,
             csv: Path | None = None, min_stint: int | None = None) -> dict:
    from app.api.tyres import SIM_MATERIAL_S, run_strategy  # local import: API module pulls in FastAPI

    rows = []
    for (season, rnd), race in raw_season.groupby(["Season", "Round"]):
        circuit = race["Circuit"].iloc[0]
        total = int(race["TotalLaps"].max())
        status = "".join(race["TrackStatus"].astype(str))
        neutralised = any(c in status for c in "4567")
        wet = bool(race["Rainfall"].eq(True).any()) or race["Compound"].isin(["INTERMEDIATE", "WET"]).any()
        actual = [a for a in features.actual_strategies(race)
                  if a["finish_position"] and a["finish_position"] <= 10 and a["stints"][-1]["end_lap"] >= total - 1]
        if not actual:
            continue
        stops = [len(a["stints"]) - 1 for a in actual]
        first_pits = [a["stints"][0]["end_lap"] for a in actual if len(a["stints"]) > 1]
        # "Undisturbed": nothing neutralised before the first stops, so the pit call was a free choice
        # (a safety car later in the race doesn't change when teams *planned* to stop).
        decision_lap = (np.median(first_pits) if first_pits else 0.6 * total) + 2
        lap_status = race.groupby("LapNumber")["TrackStatus"].agg(lambda s: "".join(map(str, s)))
        early = any(any(c in st for c in "4567") for lap, st in lap_status.items() if lap <= decision_lap)
        req = StrategyRequest(circuit=circuit, season=int(season), total_laps=total,
                              track_temp=float(race["TrackTemp"].median()), air_temp=float(race["AirTemp"].median()),
                              pit_loss=tm.pit_loss.get(circuit))
        out = run_strategy(tm, req, undercut=undercut, simulate=use_sim, min_stint=min_stint)
        rec = out["strategies"][0]
        if use_sim and out.get("simulation"):   # same rule as the advice on the page
            top = out["simulation"]["plans"][0]
            mine = next((p for p in out["simulation"]["plans"] if (p["stops"], p["pit_laps"]) == (rec["stops"], rec["pit_laps"])), None)
            if mine is None or mine["expected_gap"] >= SIM_MATERIAL_S:
                rec = top
        rows.append({"race": f"{season} R{rnd:02d} {race['EventName'].iloc[0]}", "neutralised": neutralised,
                     "neutralised_before_stops": early, "wet": wet, "actual_stops_mode": int(pd.Series(stops).mode().iloc[0]),
                     "actual_first_pit_median": float(np.median(first_pits)) if first_pits else None,
                     "rec_stops": rec["stops"], "rec_first_pit": rec["pit_laps"][0] if rec["pit_laps"] else None,
                     "rec_sequence": "-".join(rec["sequence"]),
                     "rec_shortest_stint": int(np.diff([0] + rec["pit_laps"] + [total]).min()),
                     "rec_shortest_middle": int(np.diff(rec["pit_laps"]).min()) if len(rec["pit_laps"]) > 1 else None})
    df = pd.DataFrame(rows)
    if df.empty:
        return {}
    df["stops_match"] = df["actual_stops_mode"] == df["rec_stops"]
    df["first_pit_err"] = (df["rec_first_pit"] - df["actual_first_pit_median"]).abs()
    df["signed_first_pit_err"] = df["rec_first_pit"] - df["actual_first_pit_median"]

    def summary(d):
        err = d["first_pit_err"].dropna()
        return {"races": int(len(d)), "stop_count_accuracy": round(float(d["stops_match"].mean()), 3),
                "first_pit_mae_laps": round(float(err.mean()), 2) if len(err) else None,
                "first_pit_within_5_laps": round(float((err <= 5).mean()), 3) if len(err) else None,
                # realism: teams don't plan dry stints under 8 laps, and rarely middle stints under 12
                "plans_with_stint_under_8_laps": round(float((d["rec_shortest_stint"] < 8).mean()), 3),
                "plans_with_middle_stint_under_12_laps": round(float((d["rec_shortest_middle"].fillna(99) < 12).mean()), 3)}
    clean = df[~df["neutralised_before_stops"] & ~df["wet"]]
    dry = df[~df["wet"]]
    if csv:
        df.to_csv(csv, index=False)
    return {"all_races": summary(df), "dry_races": summary(dry),
            "undisturbed_races": summary(clean) if len(clean) else None,
            "median_signed_first_pit_err_dry": float(df.loc[~df["wet"], "signed_first_pit_err"].median())}


def short_plan_share(tm: T.TyreModel, undercut: float, season: int, min_len: int = 11) -> float:
    """Share of circuits (typical conditions) whose recommended plan has a stint under `min_len`
    laps. Teams rarely plan stints that short (10% of real first stints in dry races are under
    11 laps), so a change that produces more of them is distorting plans, whatever it does to
    first-stop timing."""
    from app.api.tyres import run_strategy

    flags = []
    for circ, info in tm.circuits.items():
        req = StrategyRequest(circuit=circ, season=season, total_laps=int(info["TotalLaps"]),
                              track_temp=info["TrackTemp"], air_temp=info["AirTemp"])
        best = run_strategy(tm, req, undercut=undercut, simulate=False)["strategies"][0]
        flags.append(min(s["laps"] for s in best["stints"]) < min_len)
    return round(float(np.mean(flags)), 3)


def calibrate_undercut(tm: T.TyreModel, raw_season: pd.DataFrame) -> tuple[float, list[dict]]:
    """The undercut weight whose recommended first stops best match the teams' (lowest first-stop
    error in dry races; ties: more within +-5 laps), in a season the model never saw."""
    results = []
    for w in UNDERCUT_GRID:
        b = backtest(tm, raw_season, undercut=w)
        dry = b["dry_races"]
        results.append({"undercut": w, "first_pit_mae_laps": dry["first_pit_mae_laps"],
                        "first_pit_within_5_laps": dry["first_pit_within_5_laps"],
                        "stop_count_accuracy": dry["stop_count_accuracy"],
                        "median_signed_first_pit_err": round(b["median_signed_first_pit_err_dry"], 1)})
        print(f"     undercut {w:3.1f}: {results[-1]}", flush=True)
    best = min(results, key=lambda r: (r["first_pit_mae_laps"], -r["first_pit_within_5_laps"]))
    return best["undercut"], results


def figures(tm: T.TyreModel, metrics: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    DOCS_IMG.mkdir(parents=True, exist_ok=True)
    colours = {"SOFT": "#e10600", "MEDIUM": "#f5c400", "HARD": "#8a8a8a"}
    circuits = [c for c in ("Sakhir", "Catalunya", "Silverstone", "Monza") if c in tm.categories["Circuit"]]
    circuits = circuits or tm.categories["Circuit"][:4]
    fig, axes = plt.subplots(1, len(circuits), figsize=(4 * len(circuits), 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    season = max(int(s) for s in metrics["seasons"])
    for ax, circ in zip(axes, circuits):
        info = tm.circuits.get(circ, {})
        for comp, col in colours.items():
            cap = tm.stint_cap(circ, comp)
            curve = tm.curve(circ, comp, season, info.get("TrackTemp", 35), info.get("AirTemp", 25), cap)
            ax.plot(np.arange(1, cap + 1), curve, color=col, lw=2, label=comp.title())
        ax.set_title(circ)
        ax.set_xlabel("Tyre age (laps)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Lap time vs reference (s)")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(DOCS_IMG / "degradation_curves.png", dpi=130)
    plt.close(fig)

    cv = metrics["cross_validation"]
    names = {"linear_per_compound": "Linear\n(per compound)", "linear_per_circuit_compound": "Linear\n(per circuit+compound)",
             "lightgbm": "LightGBM\n(monotone)", "lightgbm_offsets": "LightGBM\n+ measured offsets"}
    keys = [k for k in names if k in cv]
    fig, ax = plt.subplots(figsize=(1.6 * len(keys) + 1, 3.2))
    x = np.arange(len(keys))
    chosen = "lightgbm_offsets" if metrics.get("compound_offsets", {}).get("used") else "lightgbm"
    for off, suffix, label, alpha in ((-0.2, "", "single lap", 0.45), (0.2, "_binned", "5-lap stint average", 1.0)):
        vals = [cv[k + suffix] for k in keys]
        ax.bar(x + off, vals, width=0.38, color=["#e10600" if k == chosen else "#9aa5b1" for k in keys], alpha=alpha, label=label)
        for xi, v in zip(x + off, vals):
            ax.text(xi, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, [names[k] for k in keys])
    ax.legend(frameon=False, fontsize=8)
    ax.set_ylabel("MAE (s), GroupKFold by race")
    ax.set_title("Tyre model vs baselines (lower is better)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(DOCS_IMG / "tyre_model_mae.png", dpi=130)
    plt.close(fig)

    # Learned effects (partial dependence averaged over circuits): dirty air and race progress.
    table = pd.read_parquet(PROCESSED_DIR / "tyre_table.parquet")
    sample = table.sample(min(4000, len(table)), random_state=0)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    for ax, (feat, grid, xlabel) in zip(axes, [
            ("GapAhead", np.linspace(0, 3, 31), "Gap to car ahead (s)"),
            ("RaceProgress", np.linspace(0.02, 1, 30), "Race progress (lap / race laps)"),
            ("TyreLife", np.arange(1, 31), "Tyre age (laps)")]):
        means = []
        for v in grid:
            X = T.make_X(sample.assign(**{feat: v}), tm.categories)
            means.append(tm.model.predict(X).mean())
        means = np.array(means) - means[-1 if feat == "GapAhead" else 0]
        ax.plot(grid, means, color="#e10600", lw=2.5)
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Lap time effect (s)")
    axes[0].set_title("Dirty air (vs clean air)")
    axes[1].set_title("Race progress (vs lap 1)")
    axes[2].set_title("Tyre age (vs new tyre)")
    fig.tight_layout()
    fig.savefig(DOCS_IMG / "tyre_learned_effects.png", dpi=130)
    plt.close(fig)


def main() -> None:
    if "--figures-only" in sys.argv:
        tm = T.TyreModel.load()
        figures(tm, tm.metrics)
        return
    raw = load_raw()
    table = features.build_tyre_table(raw)
    table.to_parquet(PROCESSED_DIR / "tyre_table.parquet", index=False)
    seasons = sorted(int(s) for s in table["Season"].unique())
    print(f"raw laps: {len(raw):,}  clean laps: {len(table):,}  races: {table['RaceId'].nunique()}  seasons: {seasons}", flush=True)

    categories = T.categories_of(table)
    metrics = {"seasons": seasons, "raw_laps": int(len(raw)), "clean_laps": int(len(table)),
               "races": int(table["RaceId"].nunique()), "features": TYRE_FEATURES}

    print("cross-validating (GroupKFold by race) ...", flush=True)
    cv = metrics["cross_validation"] = T.cross_validate(table)
    print("  ", cv, flush=True)

    use_offsets, weight = False, 0.0
    if len(seasons) > 2:
        latest, calib_season = seasons[-1], seasons[-2]
        train, test = table[table["Season"] < latest], table[table["Season"] == latest]
        raw_train = raw[raw["Season"] < latest]
        hold = T.score(train, test, categories)
        metrics["temporal_holdout"] = {"train_seasons": seasons[:-1], "test_season": latest,
                                       **{k: round(v, 4) for k, v in hold.items()}}
        print("  holdout:", metrics["temporal_holdout"], flush=True)

        print("compound offsets: measured vs predicted in the unseen season ...", flush=True)
        tm_plain = make_tyre_model(train, raw_train, categories, use_offsets=False)
        tm_off = make_tyre_model(train, raw_train, categories, use_offsets=True)
        checks = {"lightgbm": offset_check(tm_plain, test), "lightgbm_offsets": offset_check(tm_off, test)}
        err = {k: np.mean([c["median_abs_error"] for c in v.values()]) for k, v in checks.items()}
        use_offsets = bool(hold["lightgbm_offsets"] <= hold["lightgbm"] + 0.002
                           and cv["lightgbm_offsets"] <= cv["lightgbm"] + 0.002 and err["lightgbm_offsets"] < err["lightgbm"])
        metrics["compound_offsets"] = {"used": use_offsets, "measured_on_all_races": T.compound_offsets(table),
                                       "holdout_check": checks}
        print("  ", metrics["compound_offsets"], flush=True)

        print(f"calibrating undercut pressure on {calib_season} (model trained before it) ...", flush=True)
        cal_tm = make_tyre_model(table[table["Season"] < calib_season], raw[raw["Season"] < calib_season], categories, use_offsets)
        weight, calib = calibrate_undercut(cal_tm, raw[(raw["Season"] == calib_season) & (raw["SessionType"] == "R")])

        print(f"backtesting strategy on {latest} ...", flush=True)
        hold_tm = tm_off if use_offsets else tm_plain
        races = raw[(raw["Season"] == latest) & (raw["SessionType"] == "R")]
        variants = {"plain": backtest(hold_tm, races, undercut=0.0),
                    "undercut": backtest(hold_tm, races, undercut=weight),
                    "undercut_and_safety_cars": backtest(hold_tm, races, undercut=weight, use_sim=True)}
        for k, v in variants.items():
            print(f"   {k}: {v['dry_races']} signed {v['median_signed_first_pit_err_dry']:+.1f}", flush=True)
        p, u = variants["plain"]["dry_races"], variants["undercut"]["dry_races"]
        short = {"without": short_plan_share(hold_tm, 0.0, latest), "with": short_plan_share(hold_tm, weight, latest)}
        print(f"   circuits whose plan has a stint under 11 laps: {short}", flush=True)
        ship = (weight > 0 and u["first_pit_mae_laps"] < p["first_pit_mae_laps"]
                and u["stop_count_accuracy"] >= p["stop_count_accuracy"] and short["with"] <= short["without"])
        metrics["undercut"] = {"calibration_season": calib_season, "calibration": calib, "calibrated_weight": weight,
                               "shipped": ship, "circuits_with_stint_under_11_laps": short}
        weight = weight if ship else 0.0
        metrics["strategy_backtest_variants"] = variants
        # Headline: what the page actually advises (shipped undercut weight + safety-car simulation).
        metrics["strategy_backtest"] = backtest(hold_tm, races, undercut=weight, use_sim=True,
                                                csv=MODELS_DIR / "strategy_backtest.csv")

    print("fitting the final model on all data ...", flush=True)
    tm = make_tyre_model(table, raw, categories, use_offsets, undercut=weight, quantiles=True)
    imp = pd.Series(tm.model.booster_.feature_importance("gain"), index=TYRE_FEATURES)
    metrics["feature_importance_gain"] = (imp / imp.sum()).round(3).sort_values(ascending=False).to_dict()
    metrics["safety_cars"] = {"pooled": tm.sc_stats.get("pooled"), "cheap_stop_ratio": tm.sc_stats.get("cheap"),
                              "vsc_share": tm.sc_stats.get("vsc_share")}
    tm.metrics = metrics
    tm.save()

    all_metrics = {}
    mpath = MODELS_DIR / "metrics.json"
    if mpath.exists():
        all_metrics = json.loads(mpath.read_text())
    all_metrics["tyre_model"] = metrics
    mpath.write_text(json.dumps(all_metrics, indent=2))
    figures(tm, metrics)
    print("saved", T.MODEL_PATH, "and", mpath)


if __name__ == "__main__":
    main()
