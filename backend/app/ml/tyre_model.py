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


def fit_lgbm(df: pd.DataFrame, categories: dict) -> LGBMRegressor:
    mono = [MONOTONE.get(f, 0) for f in TYRE_FEATURES]
    # Leaf size ~0.5% of the data (400 at the full 75k laps), so small subsets don't underfit.
    params = dict(LGBM_PARAMS, min_child_samples=int(np.clip(len(df) / 190, 20, LGBM_PARAMS["min_child_samples"])))
    model = LGBMRegressor(**params, monotone_constraints=mono)
    model.fit(make_X(df, categories), df[TARGET])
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

    def curve(self, circuit: str, compound: str, season: int, track_temp: float, air_temp: float,
              max_life: int = 60, progress: float = 0.5) -> np.ndarray:
        """Predicted Delta for tyre ages 1..max_life on a fresh set, in clean air, with race
        progress held fixed (so the curve shows the tyre effect alone)."""
        life = np.arange(1, max_life + 1)
        df = pd.DataFrame({"Compound": compound, "TyreLife": life, "Circuit": circuit, "Season": season,
                           "TrackTemp": track_temp, "AirTemp": air_temp, "FreshTyre": 1,
                           "GapAhead": CLEAN_AIR_GAP, "RaceProgress": progress})
        return self.model.predict(make_X(df, self.categories))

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
        return self.model.predict(make_X(df, self.categories)).reshape(s.shape)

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
