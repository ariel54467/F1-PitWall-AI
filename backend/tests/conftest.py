import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def synthetic_lap(length=4000.0, step=5.0, corners=((800, 90), (2000, 140), (3200, 70)),
                  brake_shift=0.0, apex_penalty=0.0, seed=0):
    """A fake lap: flat-out straights at ~300 km/h with V-shaped dips at each corner.

    brake_shift moves every braking point earlier (metres); apex_penalty lowers min speed (km/h)."""
    rng = np.random.default_rng(seed)
    d = np.arange(0, length + step, step)
    v = np.full_like(d, 300.0)
    brake = np.zeros_like(d, dtype=bool)
    thr = np.full_like(d, 100.0)
    for pos, vmin in corners:
        vmin = vmin - apex_penalty
        b0 = pos - 120 - brake_shift
        into = (d >= b0) & (d <= pos)
        v[into] = np.minimum(v[into], 300 - (300 - vmin) * (d[into] - b0) / (pos - b0))
        brake[into] = True
        out = (d > pos) & (d <= pos + 300)
        v[out] = np.minimum(v[out], vmin + (300 - vmin) * (d[out] - pos) / 300)
        thr[into] = 0
        thr[(d > pos) & (d <= pos + 40)] = 30
    v = v + rng.normal(0, 0.2, len(v))
    t = np.concatenate([[0], np.cumsum(np.diff(d) / (v[1:] / 3.6))])
    return pd.DataFrame({"Distance": d, "Time": t, "Speed": v, "Throttle": thr, "Brake": brake,
                         "X": np.cos(d / length * 2 * np.pi) * 1000, "Y": np.sin(d / length * 2 * np.pi) * 1000})


@pytest.fixture
def lap():
    return synthetic_lap()


@pytest.fixture
def corners_df():
    return pd.DataFrame({"Number": [1, 2, 3], "Letter": ["", "", ""], "Distance": [800.0, 2000.0, 3200.0],
                         "X": [0, 0, 0], "Y": [0, 0, 0], "Angle": [0, 0, 0]})
