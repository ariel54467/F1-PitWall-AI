import numpy as np
import pandas as pd

from app.ml import corner_model as CM
from app.ml import corners as C
from tests.conftest import synthetic_lap


def corner_rows(corners_df, n_laps=60):
    ref = C.prepare_lap(synthetic_lap())
    length = float(ref["Distance"].iloc[-1])
    groups = C.group_corners(corners_df)
    bounds = C.segment_bounds(groups, length)
    ref_tbl = C.lap_corner_table(ref, groups, bounds)
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n_laps):
        lap = synthetic_lap(brake_shift=rng.uniform(-10, 40), apex_penalty=rng.uniform(-3, 10), seed=i + 1)
        tbl = C.corner_deltas(C.lap_corner_table(C.prepare_lap(lap, ref_length=length), groups, bounds), ref_tbl)
        rows.append(tbl.assign(Season=2026, Round=1 + i % 4))
    return pd.concat(rows, ignore_index=True)


def test_corner_model_learns_and_shap_adds_up(corners_df):
    df = CM.clean_rows(corner_rows(corners_df))
    model = CM.CornerModel(CM.fit(df))
    pred = model.model.predict(df[C.MODEL_FEATURES])
    assert np.corrcoef(pred, df[C.TARGET])[0, 1] > 0.8          # it learns what costs time

    one = df.iloc[[0, 1, 2]].reset_index(drop=True)
    phi = model.explain(one)
    ref = one[C.MODEL_FEATURES].copy()
    ref[[f for f in C.MODEL_FEATURES if f.startswith("d_")]] = 0.0
    gap = model.model.predict(one[C.MODEL_FEATURES]) - model.model.predict(ref)
    assert np.allclose(phi.sum(axis=1).to_numpy(), gap, atol=1e-6)   # exact additivity vs reference

    recs = CM.corner_recommendations(one, phi, min_loss=0.0)
    assert recs and all(CM.headline(r) for r in recs)
