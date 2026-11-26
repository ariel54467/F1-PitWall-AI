"""Train the corner time-loss model used by the driving coach.

    python -m scripts.train_corner_model
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import DATA_DIR, MODELS_DIR  # noqa: E402
from app.ml import corner_model as CM  # noqa: E402
from app.ml.corners import FEATURE_NAMES, MODEL_FEATURES  # noqa: E402

DOCS_IMG = Path(__file__).resolve().parents[2] / "docs" / "img"


def main() -> None:
    files = sorted((DATA_DIR / "raw" / "corners").glob("*.parquet"))
    if not files:
        sys.exit("No corner data. Run: python -m scripts.build_dataset corners --years 2025 2026")
    df = CM.clean_rows(pd.concat([pd.read_parquet(f) for f in files], ignore_index=True))
    sessions = df["Season"].astype(str) + "-" + df["Round"].astype(str)
    print(f"rows: {len(df):,}  sessions: {sessions.nunique()}")

    metrics = CM.cross_validate(df)
    metrics["sessions"] = int(sessions.nunique())
    print("  GroupKFold by session:", metrics)

    model = CM.fit(df)
    imp = pd.Series(model.booster_.feature_importance("gain"), index=MODEL_FEATURES)
    metrics["feature_importance_gain"] = (imp / imp.sum()).round(3).sort_values(ascending=False).to_dict()
    CM.CornerModel(model, metrics).save()

    mpath = MODELS_DIR / "metrics.json"
    all_metrics = json.loads(mpath.read_text()) if mpath.exists() else {}
    all_metrics["corner_model"] = metrics
    mpath.write_text(json.dumps(all_metrics, indent=2))

    # SHAP summary figure for the README
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    sample = df.sample(min(3000, len(df)), random_state=0)[MODEL_FEATURES]
    sv = shap.TreeExplainer(model).shap_values(sample)
    DOCS_IMG.mkdir(parents=True, exist_ok=True)
    pretty = {f"d_{k}": f"Δ {v.split(' (')[0].lower()}" for k, v in FEATURE_NAMES.items()}
    pretty.update({"ref_min_speed": "corner type: apex speed", "ref_entry_speed": "corner type: entry speed",
                   "seg_length": "corner type: segment length"})
    mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=[pretty[f] for f in MODEL_FEATURES]).sort_values()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.barh(mean_abs.index, mean_abs.values * 1000, color="#e10600")
    ax.set_xlabel("Mean |SHAP| (ms of corner time)")
    ax.set_title("What drives time loss in a corner")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(DOCS_IMG / "corner_shap.png", dpi=130)
    plt.close(fig)
    print("saved", CM.MODEL_PATH)


if __name__ == "__main__":
    main()
