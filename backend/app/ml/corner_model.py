"""Corner time-loss model + SHAP attribution.

The time lost in each corner is *measured* directly from the two laps. The model explains
*why*: trained on thousands of (lap, corner) pairs from qualifying, it learns how braking
point, apex speed, throttle pick-up and so on turn into time (relative to the fastest lap).

For one lap against a reference, SHAP splits the predicted corner loss into per-feature parts.
We run TreeSHAP with the reference lap as the single background point, so the attributions
add up exactly to f(user) - f(reference): "of the 0.18 s lost at T4, 0.11 s is the braking
point and 0.07 s is minimum speed".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold

from app.config import MODELS_DIR
from app.ml.corners import FEATURE_NAMES, MODEL_FEATURES, TARGET

MODEL_PATH = MODELS_DIR / "corner_model.joblib"

PARAMS = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=30,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.9, objective="huber", alpha=0.2,
              verbose=-1, random_state=42)


def clean_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Drop broken segments (missing data, impossible values) before training."""
    df = df.dropna(subset=MODEL_FEATURES + [TARGET])
    df = df[df[TARGET].between(-0.5, 1.5)]          # > 1.5 s in one corner = mistake/traffic
    df = df[df["d_brake_point"].abs() < 200]
    return df.reset_index(drop=True)


def fit(df: pd.DataFrame) -> LGBMRegressor:
    return LGBMRegressor(**PARAMS).fit(df[MODEL_FEATURES], df[TARGET])


def cross_validate(df: pd.DataFrame, n_splits: int = 5) -> dict:
    """GroupKFold by session: test corners always come from qualifying sessions the model never saw."""
    groups = df["Season"].astype(str) + "-" + df["Round"].astype(str)
    maes, r2s, base = [], [], []
    for tr, te in GroupKFold(n_splits=n_splits).split(df, groups=groups):
        m = fit(df.iloc[tr])
        pred = m.predict(df.iloc[te][MODEL_FEATURES])
        y = df.iloc[te][TARGET]
        maes.append(mean_absolute_error(y, pred))
        r2s.append(r2_score(y, pred))
        base.append(mean_absolute_error(y, np.full(len(y), df.iloc[tr][TARGET].median())))
    return {"mae_s": round(float(np.mean(maes)), 4), "r2": round(float(np.mean(r2s)), 3),
            "baseline_median_mae_s": round(float(np.mean(base)), 4), "rows": int(len(df))}


@dataclass
class CornerModel:
    model: LGBMRegressor
    metrics: dict = field(default_factory=dict)

    def _trees(self):
        """SHAP's parsed copy of the trees, built once and reused for every corner.

        Parsing the 600-tree model takes ~0.4 s while explaining a corner takes under 1 ms, so
        building each corner's explainer from the raw model made every analysis ~5 s slower.
        SHAP versions that can't take a parsed ensemble keep the old (slow but exact) path."""
        trees = self.__dict__.get("_shap_trees")
        if trees is None:
            bg = pd.DataFrame(np.zeros((1, len(MODEL_FEATURES))), columns=MODEL_FEATURES)
            trees = shap.TreeExplainer(self.model, data=bg, feature_perturbation="interventional").model
            try:
                shap.TreeExplainer(trees, data=bg, feature_perturbation="interventional")
            except Exception:
                trees = self.model
            self.__dict__["_shap_trees"] = trees
        return trees

    def __getstate__(self):  # the parsed trees are a cache: never save them with the model
        state = dict(self.__dict__)
        state.pop("_shap_trees", None)
        return state

    def explain(self, deltas: pd.DataFrame) -> pd.DataFrame:
        """SHAP attribution per corner, relative to the reference lap (all deltas = 0)."""
        X = deltas[MODEL_FEATURES]
        trees = self._trees()
        rows = []
        for i in range(len(X)):
            x = X.iloc[[i]]
            ref = x.copy()
            for f in MODEL_FEATURES:
                if f.startswith("d_"):
                    ref[f] = 0.0
            explainer = shap.TreeExplainer(trees, data=ref, feature_perturbation="interventional")
            phi = explainer.shap_values(x)[0]
            rows.append({f: float(v) for f, v in zip(MODEL_FEATURES, phi)})
        return pd.DataFrame(rows)

    def save(self, path=MODEL_PATH):
        joblib.dump(self, path)

    @staticmethod
    def load(path=MODEL_PATH) -> "CornerModel | None":
        try:
            return joblib.load(path)
        except FileNotFoundError:
            return None


# --------------------------------------------------------------------------- recommendations
def _tip(feature: str, delta: float, apex: bool = True) -> str | None:
    """Turn a feature difference into coaching language. delta = user - reference.
    apex=False: the corner has no slow point of its own (flat, or the exit of the one before)."""
    a = abs(delta)
    if feature == "d_brake_point":
        return (f"brake about {a:.0f} m later" if delta > 0 else
                f"you brake {a:.0f} m later than the reference but lose time; brake a little earlier and carry it smoother")
    if feature == "d_min_speed":
        if delta >= 0:
            return None
        return f"carry {a:.0f} km/h more minimum speed" if apex else f"carry {a:.0f} km/h more speed through the corner"
    if feature == "d_entry_speed":
        return f"arrive {a:.0f} km/h faster (better exit from the previous corner / later lift)" if delta < 0 else None
    if feature == "d_throttle_on":
        return f"get back on the throttle {a:.0f} m earlier" if delta > 0 else None
    if feature == "d_full_throttle":
        return f"reach full throttle {a:.0f} m sooner" if delta > 0 else None
    if feature == "d_coast":
        return f"cut {a:.0f} m of coasting (neither brake nor throttle)" if delta > 0 else None
    if feature == "d_exit_speed":
        return f"exit {a:.0f} km/h faster, prioritising the straight after" if delta < 0 else None
    return None


def corner_recommendations(deltas: pd.DataFrame, shap_df: pd.DataFrame | None,
                           min_loss: float = 0.03, top_n: int = 5) -> list[dict]:
    """Rank corners by measured time lost and explain the biggest causes."""
    recs = []
    for i, row in deltas.iterrows():
        loss = float(row[TARGET])
        if loss < min_loss:
            continue
        apex = bool(row.get("ref_has_apex", True))
        causes = []
        if shap_df is not None:
            phi = shap_df.iloc[i]
            ranked = sorted(((f, phi[f]) for f in MODEL_FEATURES if f.startswith("d_")), key=lambda t: -t[1])
            total_pos = sum(v for _, v in ranked if v > 0) or 1.0
            for f, v in ranked:
                if v < 0.01:
                    break
                tip = _tip(f, float(row[f]), apex)
                if tip:
                    causes.append({"feature": FEATURE_NAMES[f[2:]], "seconds": round(float(v), 3),
                                   "share": round(float(v) / total_pos, 2), "tip": tip})
        else:  # no trained model: fall back to simple rules on the biggest differences
            for f in ("d_brake_point", "d_min_speed", "d_throttle_on", "d_coast", "d_exit_speed"):
                tip = _tip(f, float(row[f]), apex)
                if tip and abs(row[f]) > {"d_brake_point": 8, "d_min_speed": 3, "d_throttle_on": 10,
                                          "d_coast": 10, "d_exit_speed": 3}[f]:
                    causes.append({"feature": FEATURE_NAMES[f[2:]], "seconds": None, "share": None, "tip": tip})
        recs.append({"corner": row["corner"], "time_lost": round(loss, 3), "causes": causes[:3]})
    recs.sort(key=lambda r: -r["time_lost"])
    return recs[:top_n]


def headline(rec: dict) -> str:
    if not rec["causes"]:
        return f"{rec['corner']}: losing {rec['time_lost']:.2f} s"
    parts = "; ".join(c["tip"] + (f" ({c['share']:.0%})" if c["share"] else "") for c in rec["causes"])
    return f"{rec['corner']}: losing {rec['time_lost']:.2f} s. {parts[0].upper()}{parts[1:]}."
