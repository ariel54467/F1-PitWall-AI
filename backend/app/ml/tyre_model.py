"""Tyre degradation model.

Predicts Delta: how much slower than the driver's reference pace a lap is, given compound,
tyre age, circuit, season and temperatures (fuel effect already removed, see features.py).

Key design choices (good interview talking points):
* LightGBM, gradient-boosted trees: handles non-linear degradation, interactions such as
  "softs at a hot track" and categorical circuits, with no manual feature crosses.
* Monotone constraint on TyreLife: the model is *forced* to predict that an older tyre is
  never faster, all else equal. This bakes in domain knowledge and stops noise creating
  physically impossible curves, which the strategy optimiser would otherwise exploit.
* Huber loss: lap times still contain outliers after cleaning (traffic, small mistakes).
  Huber is quadratic for small errors and linear for big ones, so outliers pull less.
* GroupKFold by race: laps from the same race are highly correlated (same track state,
  same weather). Random K-fold would leak that and give an over-optimistic score.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold

from app.config import DRY_COMPOUNDS, MODELS_DIR
from app.data.features import CATEGORICAL, CLEAN_AIR_GAP, TARGET, TYRE_FEATURES

MODEL_PATH = MODELS_DIR / "tyre_model.joblib"

# Chosen with GroupKFold experiments: small trees + large leaves (min_child_samples) regularise
# against lap-time noise, and Huber with a small delta beat both L2 (0.68 s MAE) and delta=1.0.
LGBM_PARAMS = dict(
    n_estimators=500, learning_rate=0.03, num_leaves=15, min_child_samples=400,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.9, reg_lambda=1.0,
    objective="huber", alpha=0.5, verbose=-1, random_state=42,
)
NUMERIC = [f for f in TYRE_FEATURES if f not in CATEGORICAL]


def make_X(df: pd.DataFrame, categories: dict[str, list[str]]) -> pd.DataFrame:
    X = df[TYRE_FEATURES].copy()
    for col in CATEGORICAL:
        X[col] = pd.Categorical(X[col], categories=categories[col])
    for col in NUMERIC:
        X[col] = X[col].astype(float)
    return X


# +1: prediction may only rise with this feature; -1: may only fall.
MONOTONE = {"TyreLife": 1, "GapAhead": -1}   # older tyre never faster; more clean air never slower


def measure_compounds(df: pd.DataFrame, min_laps: int = 30) -> pd.DataFrame:
    """Compound pace measured race by race, straight from the lap times.

    Per race, a robust (Huber) regression on clean laps:
        LapTime = driver's own pace + compound offset + slope[compound] * TyreLife + trend * LapNumber
    Tyre age resets at every stop while the lap number keeps counting, which separates tyre wear
    from fuel burn and track evolution (both in `trend`). Offsets are relative to HARD."""
    rows = []
    if not {"RaceId", "Driver", "Compound", "TyreLife", "LapNumber", "LapTime_s"} <= set(df.columns):
        return pd.DataFrame()
    for race, d in df.groupby("RaceId"):
        comps = [c for c in DRY_COMPOUNDS if (d["Compound"] == c).sum() >= min_laps]
        if "HARD" not in comps or len(comps) < 2:
            continue
        d = d[d["Compound"].isin(comps)]
        X = pd.get_dummies(d["Driver"].astype(str), dtype=float)
        for c in comps:
            if c != "HARD":
                X[f"off_{c}"] = (d["Compound"] == c).astype(float)
            X[f"slope_{c}"] = (d["Compound"] == c) * d["TyreLife"].astype(float)
        X["trend"] = d["LapNumber"].astype(float)
        fit = HuberRegressor(epsilon=1.35, alpha=1e-4, max_iter=2000, fit_intercept=False).fit(
            X.to_numpy(), d["LapTime_s"].to_numpy())
        coef = dict(zip(X.columns, fit.coef_))
        rows.append({"RaceId": race, **{k: float(v) for k, v in coef.items()
                                        if k.startswith(("off_", "slope_")) or k == "trend"}})
    return pd.DataFrame(rows)


def compound_offsets(df: pd.DataFrame) -> dict[str, float]:
    """How much faster each compound is than HARD when new: the median over races of
    measure_compounds (single races are noisy, the median is stable)."""
    m = measure_compounds(df)
    out = {"HARD": 0.0}
    for c in ("SOFT", "MEDIUM"):
        col = f"off_{c}"
        if col in m and m[col].notna().sum() >= 5:
            out[c] = round(float(m[col].median()), 3)
    return out


def offset_of(compound: pd.Series, offsets: dict | None) -> np.ndarray:
    return compound.map(offsets or {}).fillna(0.0).to_numpy(dtype=float)


def fit_lgbm(df: pd.DataFrame, categories: dict, offsets: dict | None = None, **overrides) -> LGBMRegressor:
    """offsets: measured compound offsets (compound_offsets) taken out of the target, so the trees
    model everything else; add them back when predicting (TyreModel does)."""
    # Leaf size ~0.5% of the data (400 at the full 75k laps), so small subsets don't underfit.
    params = dict(LGBM_PARAMS, min_child_samples=int(np.clip(len(df) / 190, 20, LGBM_PARAMS["min_child_samples"])))
    params.update(overrides)
    # LightGBM can't combine monotone constraints with the quantile objective (uncertainty bands).
    if params["objective"] != "quantile":
        params["monotone_constraints"] = [MONOTONE.get(f, 0) for f in TYRE_FEATURES]
    model = LGBMRegressor(**params)
    model.fit(make_X(df, categories), df[TARGET] - offset_of(df["Compound"], offsets))
    return model


class CompoundLinearBaseline:
    """Delta = a + b * TyreLife, fitted separately per compound (optionally per circuit too).

    Fitted with a Huber loss too, so the comparison with LightGBM is about the model, not the loss."""

    def __init__(self, per_circuit: bool = False):
        self.per_circuit = per_circuit
        self.models: dict = {}

    @staticmethod
    def _fit(g: pd.DataFrame):
        return HuberRegressor(epsilon=1.35, max_iter=500).fit(g[["TyreLife"]].to_numpy(float), g[TARGET].to_numpy())

    def fit(self, df: pd.DataFrame):
        for comp, g in df.groupby("Compound"):
            self.models[(comp,)] = self._fit(g)
        if self.per_circuit:
            for (circ, comp), g in df.groupby(["Circuit", "Compound"]):
                if len(g) >= 30:
                    self.models[(circ, comp)] = self._fit(g)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        df = df.reset_index(drop=True)
        out = np.full(len(df), np.nan)
        if self.per_circuit:
            for key, idx in df.groupby(["Circuit", "Compound"]).indices.items():
                if key in self.models:
                    out[idx] = self.models[key].predict(df.loc[idx, ["TyreLife"]].to_numpy(float))
        for comp, idx in df.groupby("Compound").indices.items():
            todo = idx[np.isnan(out[idx])]
            if len(todo) and (comp,) in self.models:
                out[todo] = self.models[(comp,)].predict(df.loc[todo, ["TyreLife"]].to_numpy(float))
        return np.nan_to_num(out)


def categories_of(df: pd.DataFrame) -> dict[str, list[str]]:
    return {c: sorted(df[c].dropna().astype(str).unique().tolist()) for c in CATEGORICAL}


def binned_mae(df_test: pd.DataFrame, pred: np.ndarray, width: int = 5) -> float:
    """MAE after averaging every `width` laps of each stint.

    Single laps carry noise no tyre model can explain (a lock-up, a slow lap behind a backmarker).
    Averaging within a stint removes most of it, so this measures how well the degradation
    *trend* is captured, which is what the strategy optimiser relies on."""
    d = df_test.assign(_pred=pred, _bin=(df_test["TyreLife"] // width).astype(int))
    g = d.groupby(["RaceId", "Driver", "Stint", "_bin"])[[TARGET, "_pred"]].mean()
    return mean_absolute_error(g[TARGET], g["_pred"])


def score(df_train: pd.DataFrame, df_test: pd.DataFrame, categories: dict) -> dict:
    preds = {"lightgbm": fit_lgbm(df_train, categories).predict(make_X(df_test, categories))}
    # Same model with compound offsets measured on the training races only (no leakage).
    offsets = compound_offsets(df_train)
    preds["lightgbm_offsets"] = (fit_lgbm(df_train, categories, offsets).predict(make_X(df_test, categories))
                                 + offset_of(df_test["Compound"], offsets))
    for name, per_circ in (("linear_per_compound", False), ("linear_per_circuit_compound", True)):
        preds[name] = CompoundLinearBaseline(per_circuit=per_circ).fit(df_train).predict(df_test)
    res = {}
    for name, p in preds.items():
        res[name] = mean_absolute_error(df_test[TARGET], p)
        res[f"{name}_binned"] = binned_mae(df_test, p)
    return res


def cross_validate(df: pd.DataFrame, n_splits: int = 5) -> dict:
    categories = categories_of(df)
    folds = []
    for tr, te in GroupKFold(n_splits=n_splits).split(df, groups=df["RaceId"]):
        folds.append(score(df.iloc[tr], df.iloc[te], categories))
    return {k: round(float(np.mean([f[k] for f in folds])), 4) for k in folds[0]}


@dataclass
class TyreModel:
    model: LGBMRegressor
    categories: dict
    max_life: dict = field(default_factory=dict)      # (circuit|None, compound) -> longest well-observed stint
    pit_loss: dict = field(default_factory=dict)      # circuit -> seconds
    circuits: dict = field(default_factory=dict)      # circuit -> {TotalLaps, TrackTemp, AirTemp}
    metrics: dict = field(default_factory=dict)
    # Added later, so models saved before them lack the attributes: read with getattr(tm, ..., default).
    sc_stats: dict = field(default_factory=dict)      # safety-car rates per circuit (features.safety_car_stats)
    undercut: float = 0.0                             # undercut-pressure weight (strategy.CostModel)
    quantile_models: dict = field(default_factory=dict)   # 0.1 / 0.9 -> LGBMRegressor, for uncertainty bands
    offsets: dict = field(default_factory=dict)       # measured compound offsets the trees were trained without
    min_stint: int = 3                                # shortest planned stint (live mode may still box now)

    def _predict(self, df: pd.DataFrame, model=None) -> np.ndarray:
        """Trees + the measured compound offsets they were trained without (if any)."""
        return ((model or self.model).predict(make_X(df, self.categories))
                + offset_of(df["Compound"], getattr(self, "offsets", None)))

    @staticmethod
    def _curve_df(circuit, compound, season, track_temp, air_temp, max_life, progress) -> pd.DataFrame:
        return pd.DataFrame({"Compound": compound, "TyreLife": np.arange(1, max_life + 1), "Circuit": circuit,
                             "Season": season, "TrackTemp": track_temp, "AirTemp": air_temp, "FreshTyre": 1,
                             "GapAhead": CLEAN_AIR_GAP, "RaceProgress": progress})

    def curve(self, circuit: str, compound: str, season: int, track_temp: float, air_temp: float,
              max_life: int = 60, progress: float = 0.5) -> np.ndarray:
        """Predicted Delta for tyre ages 1..max_life on a fresh set, in clean air, with race
        progress held fixed (so the curve shows the tyre effect alone)."""
        return self._predict(self._curve_df(circuit, compound, season, track_temp, air_temp, max_life, progress))

    def band(self, circuit: str, compound: str, season: int, track_temp: float, air_temp: float,
             max_life: int = 60, progress: float = 0.5) -> tuple[np.ndarray, np.ndarray] | None:
        """Where 80% of single laps fall (10th-90th percentile), for the same inputs as curve().
        None for models saved without the quantile models."""
        qm = getattr(self, "quantile_models", None) or {}
        if 0.1 not in qm or 0.9 not in qm:
            return None
        df = self._curve_df(circuit, compound, season, track_temp, air_temp, max_life, progress)
        lo, hi = self._predict(df, qm[0.1]), self._predict(df, qm[0.9])
        return np.minimum(lo, hi), np.maximum(lo, hi)

    def lap_grid(self, circuit: str, compound: str, season: int, track_temp: float, air_temp: float,
                 total_laps: int, starts: np.ndarray, max_age: int, age0: int = 0) -> np.ndarray:
        """Predicted Delta for the a-th lap (a = 1..max_age) of a stint starting on race lap s,
        on a tyre that already had age0 laps. Shape (len(starts), max_age).

        The race-lap dependence matters: the same tyre age costs a different amount early in the
        race (heavy car, green track) than late on."""
        starts = np.asarray(starts)
        s, a = np.meshgrid(starts, np.arange(1, max_age + 1), indexing="ij")
        lap = np.minimum(s + a - 1, total_laps)
        df = pd.DataFrame({"Compound": compound, "TyreLife": (age0 + a).ravel(), "Circuit": circuit,
                           "Season": season, "TrackTemp": track_temp, "AirTemp": air_temp,
                           "FreshTyre": int(age0 == 0), "GapAhead": CLEAN_AIR_GAP,
                           "RaceProgress": (lap / total_laps).ravel()})
        return self._predict(df).reshape(s.shape)

    def stint_cap(self, circuit: str, compound: str) -> int:
        """Longest stint we trust. Trees can't extrapolate: past the longest stints seen in
        training the curve goes flat, which would make absurdly long stints look free."""
        return int(self.max_life.get((circuit, compound)) or self.max_life.get((None, compound), 40))

    def save(self, path=MODEL_PATH):
        joblib.dump(self, path)

    @staticmethod
    def load(path=MODEL_PATH) -> "TyreModel":
        return joblib.load(path)


def observed_max_life(df: pd.DataFrame, q: float = 0.95) -> dict:
    out = {}
    for comp, g in df.groupby("Compound"):
        out[(None, comp)] = int(np.ceil(g["TyreLife"].quantile(q)))
    for (circ, comp), g in df.groupby(["Circuit", "Compound"]):
        if len(g) >= 50:
            out[(circ, comp)] = int(np.ceil(g["TyreLife"].quantile(q)))
    return out


def find_cliff(curve: np.ndarray, min_slope: float = 0.12) -> int | None:
    """First tyre age where degradation clearly accelerates (smoothed slope above threshold
    and at least double the early-stint slope). None if no cliff within the curve."""
    if len(curve) < 8:
        return None
    slope = np.convolve(np.diff(curve), np.ones(3) / 3, mode="same")
    early = max(float(np.median(slope[:8])), 0.01)
    for i in range(5, len(slope)):
        if slope[i] > min_slope and slope[i] > 2 * early:
            return i + 1
    return None


__all__ = ["TyreModel", "fit_lgbm", "cross_validate", "score", "categories_of", "observed_max_life",
           "find_cliff", "DRY_COMPOUNDS", "make_X"]
