"""Train and evaluate the tyre-degradation model, backtest the strategy optimiser, save everything.

    python -m scripts.train_tyre_model

Steps
1. Load raw laps -> clean -> modelling table (app/data/features.py).
2. GroupKFold-by-race cross-validation: LightGBM vs two linear baselines.
3. Temporal holdout: train on earlier seasons, test on the latest one (the realistic use case).
4. Strategy backtest on the latest season, using the holdout model: does the recommended
   number of stops / first pit lap match what the top-10 finishers actually did?
5. Fit the final model on all data and save the artifact, metrics.json and figures.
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


def load_raw() -> pd.DataFrame:
    files = sorted(RAW_LAPS_DIR.glob("*.parquet"))
    if not files:
        sys.exit("No raw laps found. Run: python -m scripts.build_dataset laps")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def make_tyre_model(table: pd.DataFrame, raw: pd.DataFrame, categories: dict) -> T.TyreModel:
    model = T.fit_lgbm(table, categories)
    pit = features.pit_loss_by_circuit(raw).set_index("Circuit")["PitLoss"].to_dict()
    circ = features.race_summary(raw).set_index("Circuit")[["TotalLaps", "TrackTemp", "AirTemp"]]
    circ = {k: {kk: (int(vv) if kk == "TotalLaps" else round(float(vv), 1)) for kk, vv in v.items()}
            for k, v in circ.to_dict(orient="index").items()}
    return T.TyreModel(model, categories, T.observed_max_life(table), pit, circ)


def backtest(tm: T.TyreModel, raw_season: pd.DataFrame) -> dict:
    from app.api.tyres import run_strategy  # local import: API module pulls in FastAPI

    rows = []
    for (season, rnd), race in raw_season.groupby(["Season", "Round"]):
        circuit = race["Circuit"].iloc[0]
        total = int(race["TotalLaps"].max())
        status = "".join(race["TrackStatus"].astype(str))
        neutralised = any(c in status for c in "4567")
        wet = bool(race["Rainfall"].fillna(False).astype(bool).any()) or \
            race["Compound"].isin(["INTERMEDIATE", "WET"]).any()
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
        rec = run_strategy(tm, req)["strategies"][0]
        rows.append({"race": f"{season} R{rnd:02d} {race['EventName'].iloc[0]}", "neutralised": neutralised,
                     "neutralised_before_stops": early, "wet": wet, "actual_stops_mode": int(pd.Series(stops).mode().iloc[0]),
                     "actual_first_pit_median": float(np.median(first_pits)) if first_pits else None,
                     "rec_stops": rec["stops"], "rec_first_pit": rec["pit_laps"][0] if rec["pit_laps"] else None,
                     "rec_sequence": "-".join(rec["sequence"])})
    df = pd.DataFrame(rows)
    if df.empty:
        return {}
    df["stops_match"] = df["actual_stops_mode"] == df["rec_stops"]
    df["first_pit_err"] = (df["rec_first_pit"] - df["actual_first_pit_median"]).abs()

    def summary(d):
        err = d["first_pit_err"].dropna()
        return {"races": int(len(d)), "stop_count_accuracy": round(float(d["stops_match"].mean()), 3),
                "first_pit_mae_laps": round(float(err.mean()), 2) if len(err) else None,
                "first_pit_within_5_laps": round(float((err <= 5).mean()), 3) if len(err) else None}
    clean = df[~df["neutralised_before_stops"] & ~df["wet"]]
    dry = df[~df["wet"]]
    df["signed_first_pit_err"] = df["rec_first_pit"] - df["actual_first_pit_median"]
    df.to_csv(MODELS_DIR / "strategy_backtest.csv", index=False)
    return {"all_races": summary(df), "dry_races": summary(dry),
            "undisturbed_races": summary(clean) if len(clean) else None,
            "median_signed_first_pit_err_dry": float(df.loc[~df["wet"], "signed_first_pit_err"].median())}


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
    names = {"linear_per_compound": "Linear\n(per compound)",
             "linear_per_circuit_compound": "Linear\n(per circuit+compound)", "lightgbm": "LightGBM\n(monotone)"}
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    keys = ["linear_per_compound", "linear_per_circuit_compound", "lightgbm"]
    x = np.arange(len(keys))
    for off, suffix, label, alpha in ((-0.2, "", "single lap", 0.45), (0.2, "_binned", "5-lap stint average", 1.0)):
        vals = [cv[k + suffix] for k in keys]
        ax.bar(x + off, vals, width=0.38, color=["#9aa5b1", "#9aa5b1", "#e10600"], alpha=alpha, label=label)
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
    print(f"raw laps: {len(raw):,}  clean laps: {len(table):,}  races: {table['RaceId'].nunique()}  seasons: {seasons}")

    categories = T.categories_of(table)
    metrics = {"seasons": seasons, "raw_laps": int(len(raw)), "clean_laps": int(len(table)),
               "races": int(table["RaceId"].nunique()), "features": TYRE_FEATURES}

    print("cross-validating (GroupKFold by race) ...")
    metrics["cross_validation"] = T.cross_validate(table)
    print("  ", metrics["cross_validation"])

    if len(seasons) > 1:
        latest = seasons[-1]
        train, test = table[table["Season"] < latest], table[table["Season"] == latest]
        metrics["temporal_holdout"] = {"train_seasons": seasons[:-1], "test_season": latest,
                                       **{k: round(v, 4) for k, v in T.score(train, test, categories).items()}}
        print("  holdout:", metrics["temporal_holdout"])
        print("backtesting strategy on", latest, "...")
        hold = make_tyre_model(train, raw[raw["Season"] < latest], categories)
        metrics["strategy_backtest"] = backtest(hold, raw[(raw["Season"] == latest) & (raw["SessionType"] == "R")])
        print("  ", metrics["strategy_backtest"])

    tm = make_tyre_model(table, raw, categories)
    imp = pd.Series(tm.model.booster_.feature_importance("gain"), index=TYRE_FEATURES)
    metrics["feature_importance_gain"] = (imp / imp.sum()).round(3).sort_values(ascending=False).to_dict()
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
