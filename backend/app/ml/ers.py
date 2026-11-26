"""ERS (hybrid energy) deployment optimiser. This is a physics simulation, not a trained model.

Real ERS data is not public, so we answer the question teams actually solve: *given this lap's
speed profile and the energy rules, where should the battery energy be spent and where should
it be harvested to minimise lap time?*

1. The lap is cut into 20 m bins, each classed as full-throttle, braking or partial.
2. Value of energy per bin. One joule of extra kinetic energy at speed v gives dv = dE/(m*v).
   That extra speed saves ds*dv/v^2 seconds on every following bin, until the car brakes or
   lifts. It also bleeds away through extra drag (2*k*v*dv) and because the engine's force P/v
   falls as speed rises, so we discount it exponentially. Result: energy is worth most at low
   speed with a long full-throttle run ahead, i.e. slow-corner exits.
3. A linear program (scipy/HiGHS) chooses deploy / harvest power per bin under the rules:
   MGU-K power limit, per-lap harvest (and, before 2026, deploy) limits, a battery
   state-of-charge window that must hold at every point of the lap, and in race mode
   "energy-neutral": the battery must end the lap at least as full as it started.
4. It is compared with a naive strategy (deploy flat-out from the start of every straight
   until the battery is empty) to show what optimisation is worth.

The figures are simplified estimates. The useful output is *where* to deploy and harvest and the
relative gain, not an exact lap time.
"""
from __future__ import annotations

import queue
import threading
from concurrent.futures import Future
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linprog

BIN_M = 20.0
FULL_THROTTLE = 95.0


# --------------------------------------------------------------------------- solver thread
# SciPy's bundled HiGHS keeps per-thread state, and on Windows it corrupts memory when a thread
# that has run a solve exits (access violation / heap corruption that kills the process).
# Web servers run requests on pooled worker threads that come and go (anyio retires idle ones
# after ~10 s), so every solve goes through ONE daemon thread that lives as long as the process.
# A solve takes well under 0.1 s, so running them one at a time costs nothing noticeable.
_jobs: queue.SimpleQueue = queue.SimpleQueue()
_solver_lock = threading.Lock()
_solver: threading.Thread | None = None


def _solver_loop() -> None:
    while True:
        fn, args, kwargs, fut = _jobs.get()
        if not fut.set_running_or_notify_cancel():
            continue
        try:
            fut.set_result(fn(*args, **kwargs))
        except BaseException as exc:  # keep the loop alive whatever happens in one solve
            fut.set_exception(exc)


def _on_solver_thread(fn, *args, **kwargs):
    global _solver
    with _solver_lock:
        if _solver is None or not _solver.is_alive():
            _solver = threading.Thread(target=_solver_loop, name="highs-solver", daemon=True)
            _solver.start()
    fut: Future = Future()
    _jobs.put((fn, args, kwargs, fut))
    return fut.result()


@dataclass
class ErsRules:
    name: str
    mgu_k_kw: float                 # max MGU-K power, deploy and harvest
    harvest_limit_mj: float         # max energy MGU-K may recover per lap
    deploy_limit_mj: float | None   # max energy battery -> MGU-K per lap (None = no explicit limit)
    soc_window_mj: float            # usable battery state-of-charge window
    mguh_mj_per_lap: float          # free energy from the MGU-H (pre-2026 only), spread over full-throttle
    ice_kw: float                   # combustion engine power (sets how fast extra speed bleeds off)
    taper_start_kmh: float | None   # 2026: MGU-K deploy power ramps down at high speed
    taper_end_kmh: float | None
    car_mass_kg: float
    drag_k: float = 0.75            # 0.5 * air density * CdA  [kg/m]
    eta_harvest: float = 0.85       # wheel -> battery
    eta_deploy: float = 0.90        # battery -> wheel


PRESETS = {
    # 2014-2025 hybrid rules: 120 kW MGU-K, 4 MJ/lap battery->K, 2 MJ/lap K->battery, plus MGU-H.
    "2022-2025": ErsRules("2022-2025", 120, 2.0, 4.0, 4.0, 2.0, 560, None, None, 850),
    # 2026 rules: 350 kW MGU-K, ~8.5 MJ/lap recovery, MGU-H removed, ~50/50 ICE/electric split,
    # deploy power tapering at high speed. Taper and SOC window are approximations (configurable).
    "2026": ErsRules("2026", 350, 8.5, None, 4.0, 0.0, 400, 290, 355, 810),
}


# --------------------------------------------------------------------------- lap -> bins
def build_bins(lap: pd.DataFrame, bin_m: float = BIN_M) -> pd.DataFrame:
    """Aggregate a 5 m-grid lap (see corners.prepare_lap) into bin_m bins."""
    idx = (lap["Distance"] // bin_m).astype(int)
    g = lap.groupby(idx)
    bins = pd.DataFrame({
        "start": g["Distance"].min(),
        "v": g["Speed"].mean() / 3.6,
        "v_in": g["Speed"].first() / 3.6,
        "v_out": g["Speed"].last() / 3.6,
        "throttle": g["Throttle"].mean(),
        "brake_frac": g["Brake"].mean(),
    }).reset_index(drop=True)
    for c in ("X", "Y"):
        if c in lap:
            bins[c] = g[c].mean().to_numpy()
    bins["ds"] = bin_m
    bins["dt"] = bins["ds"] / bins["v"].clip(lower=5)
    bins["mode"] = np.where(bins["brake_frac"] >= 0.5, "brake",
                            np.where((bins["throttle"] >= FULL_THROTTLE) & (bins["brake_frac"] == 0), "full", "partial"))
    return bins


def energy_value(bins: pd.DataFrame, r: ErsRules) -> np.ndarray:
    """g_i = seconds saved per joule of extra kinetic energy added in bin i (0 outside full-throttle).

    Backward recursion over each full-throttle run: G_i = ds/(m v_i^3) + exp(-lambda_i ds) * G_{i+1}
    where lambda = (2k + P_ice/v^3)/m is the rate at which the extra energy is lost."""
    v = bins["v"].clip(lower=5).to_numpy()
    ds = bins["ds"].to_numpy()
    full = (bins["mode"] == "full").to_numpy()
    m, p_ice = r.car_mass_kg, r.ice_kw * 1e3
    lam = (2 * r.drag_k + p_ice / v**3) / m
    g = np.zeros(len(v))
    nxt = 0.0
    for i in range(len(v) - 1, -1, -1):
        if not full[i]:
            nxt = 0.0
            continue
        g[i] = ds[i] / (m * v[i] ** 3) + np.exp(-lam[i] * ds[i]) * nxt
        nxt = g[i]
    return g


def deploy_power_cap(v_kmh: np.ndarray, r: ErsRules) -> np.ndarray:
    p = np.full(len(v_kmh), r.mgu_k_kw * 1e3)
    if r.taper_start_kmh and r.taper_end_kmh:
        frac = np.clip((r.taper_end_kmh - v_kmh) / (r.taper_end_kmh - r.taper_start_kmh), 0, 1)
        p = p * frac
    return p


# --------------------------------------------------------------------------- optimisation
def _solve(bins, g, r: ErsRules, mode: str, extra_energy_j: float = 0.0):
    n = len(bins)
    full = (bins["mode"] == "full").to_numpy()
    brake = (bins["mode"] == "brake").to_numpy()
    dt = bins["dt"].to_numpy()
    v = bins["v"].to_numpy()
    p_k = r.mgu_k_kw * 1e3

    e_cap = np.where(full, deploy_power_cap(v * 3.6, r) * dt, 0.0)
    c_cap = np.where(full, p_k * dt, 0.0)               # harvest at full throttle ("super-clipping")
    ke_drop = np.maximum(0.0, 0.5 * r.car_mass_kg * (bins["v_in"] ** 2 - bins["v_out"] ** 2).to_numpy())
    h_cap = np.where(brake, np.minimum(p_k * dt, 0.6 * ke_drop), 0.0)  # MGU-K is on the rear axle only

    # Free MGU-H energy, spread over full-throttle time.
    mguh = np.zeros(n)
    if r.mguh_mj_per_lap > 0 and full.any():
        mguh[full] = r.mguh_mj_per_lap * 1e6 * dt[full] / dt[full].sum()
    mguh_cum = np.cumsum(mguh)

    window = r.soc_window_mj * 1e6
    soc0 = window if mode == "quali" else window / 2

    # Variables: x = [e(0..n-1), c(0..n-1), h(0..n-1)]
    cost = np.concatenate([-g * r.eta_deploy, g, np.zeros(n)])
    tri = np.tril(np.ones((n, n)))
    # SOC_k = soc0 + mguh_cum_k + sum_{i<=k} eta_h (c_i + h_i) - e_i
    net = np.hstack([tri, -r.eta_harvest * tri, -r.eta_harvest * tri])  # = soc0 + mguh_cum - SOC_k
    A = [net, -net]
    b = [soc0 + mguh_cum, window - soc0 - mguh_cum]
    # per-lap harvest limit (energy through the MGU-K)
    A.append(np.concatenate([np.zeros(n), np.ones(n), np.ones(n)])[None, :])
    b.append(np.array([r.harvest_limit_mj * 1e6]))
    if r.deploy_limit_mj is not None:
        A.append(np.concatenate([np.ones(n), np.zeros(2 * n)])[None, :])
        b.append(np.array([r.deploy_limit_mj * 1e6]))
    if mode == "race":  # energy neutral: SOC_end >= soc0 (minus any extra energy we gift for sensitivity)
        A.append(net[-1][None, :])
        b.append(np.array([mguh_cum[-1] + extra_energy_j]))
    bounds = [(0, ub) for ub in np.concatenate([e_cap, c_cap, h_cap])]
    res = _on_solver_thread(linprog, cost, A_ub=np.vstack(A), b_ub=np.concatenate(b), bounds=bounds,
                            method="highs")
    if not res.success:
        raise RuntimeError(f"ERS optimisation failed: {res.message}")
    x = res.x
    e, c, h = x[:n], x[n:2 * n], x[2 * n:]
    soc = soc0 + mguh_cum + np.cumsum(r.eta_harvest * (c + h) - e)
    return e, c, h, soc, -res.fun, soc0


def _naive(bins, g, r: ErsRules, mode: str) -> tuple[float, np.ndarray]:
    """Deploy at full power from the start of every straight until energy runs out; harvest all braking.
    Returns the lap time it gains and the energy deployed per bin (J)."""
    full = (bins["mode"] == "full").to_numpy()
    brake = (bins["mode"] == "brake").to_numpy()
    dt, v = bins["dt"].to_numpy(), bins["v"].to_numpy()
    p_k = r.mgu_k_kw * 1e3
    ke_drop = np.maximum(0.0, 0.5 * r.car_mass_kg * (bins["v_in"] ** 2 - bins["v_out"] ** 2).to_numpy())
    h_cap = np.where(brake, np.minimum(p_k * dt, 0.6 * ke_drop), 0.0)
    harvest = np.minimum(np.cumsum(h_cap), r.harvest_limit_mj * 1e6)
    harvest = np.diff(np.concatenate([[0], harvest]))
    total_in = r.eta_harvest * harvest.sum() + r.mguh_mj_per_lap * 1e6
    window = r.soc_window_mj * 1e6
    budget = total_in if mode == "race" else total_in + window
    if r.deploy_limit_mj is not None:
        budget = min(budget, r.deploy_limit_mj * 1e6)
    e_cap = np.where(full, deploy_power_cap(v * 3.6, r) * dt, 0.0)
    e = np.zeros(len(bins))
    left = budget
    for i in np.flatnonzero(full):
        e[i] = min(e_cap[i], left)
        left -= e[i]
        if left <= 0:
            break
    return float((g * r.eta_deploy * e).sum()), e


def _zones(bins, values, kind, labeler, min_kj=20.0):
    zones, start = [], None
    for i, val in enumerate(np.append(values, 0)):
        if val > 1e3 and start is None:
            start = i
        elif val <= 1e3 and start is not None:
            energy = values[start:i].sum() / 1e3
            if energy >= min_kj:
                s, e = float(bins["start"].iloc[start]), float(bins["start"].iloc[i - 1] + BIN_M)
                zones.append({"type": kind, "start_m": round(s), "end_m": round(e),
                              "energy_kj": round(energy), "label": labeler(s, e, kind)})
            start = None
    return zones


def make_labeler(corner_groups: list[dict] | None):
    def label(s, e, kind):
        if not corner_groups:
            return f"{s:.0f}–{e:.0f} m"
        before = [g for g in corner_groups if g["end"] <= s + 40]
        after = [g for g in corner_groups if g["start"] >= e - 40]
        b = after[0]["label"] if after else "the finish line"
        if kind == "harvest":
            return f"braking into {b}"
        if kind == "clip":
            return f"end of the straight before {b}"
        a = f"{before[-1]['label']} exit" if before else "start/finish straight"
        return f"{a} → {b}"
    return label


def optimise_lap(lap: pd.DataFrame, rules: ErsRules, mode: str = "race",
                 corner_groups: list[dict] | None = None) -> dict:
    bins = build_bins(lap)
    g = energy_value(bins, rules)
    e, c, h, soc, gain, soc0 = _solve(bins, g, rules, mode)
    naive_gain, naive_e = _naive(bins, g, rules, mode)
    # Sensitivity: how much is 100 kJ more harvest worth? (finite difference, race mode only)
    value_100kj = None
    if mode == "race":
        try:
            value_100kj = _solve(bins, g, rules, mode, extra_energy_j=1e5)[4] - gain
        except RuntimeError:
            pass

    labeler = make_labeler(corner_groups)
    deploy_z = _zones(bins, e, "deploy", labeler)
    harvest_z = _zones(bins, h, "harvest", labeler)
    clip_z = _zones(bins, c, "clip", labeler)
    dt = bins["dt"].to_numpy()

    trace = pd.DataFrame({
        "distance": bins["start"].round(1), "speed_kmh": (bins["v"] * 3.6).round(1),
        "deploy_kw": (e / dt / 1e3).round(1), "harvest_kw": ((c + h) / dt / 1e3).round(1),
        "harvest_brake_kw": (h / dt / 1e3).round(1), "harvest_clip_kw": (c / dt / 1e3).round(1),
        "naive_deploy_kw": (naive_e / dt / 1e3).round(1),
        "soc_mj": (soc / 1e6).round(3), "mode": bins["mode"],
        "value_ms_per_100kj": (g * 1e5 * 1e3).round(3),
    })
    if "X" in bins:
        trace["x"], trace["y"] = bins["X"].round(1), bins["Y"].round(1)

    totals = {
        "deployed_mj": round(e.sum() / 1e6, 2), "harvested_braking_mj": round(h.sum() / 1e6, 2),
        "harvested_clipping_mj": round(c.sum() / 1e6, 2), "soc_start_mj": round(soc0 / 1e6, 2),
        "soc_end_mj": round(float(soc[-1]) / 1e6, 2),
        "time_gain_s": round(gain, 3), "naive_gain_s": round(naive_gain, 3),
        "improvement_vs_naive_s": round(gain - naive_gain, 3),
        "value_of_100kj_s": round(value_100kj, 4) if value_100kj is not None else None,
    }
    return {"rules": asdict(rules), "mode": mode, "totals": totals,
            "zones": deploy_z + harvest_z + clip_z, "trace": trace.to_dict(orient="records"),
            "recommendations": recommendations(deploy_z, harvest_z, clip_z, totals, rules, mode)}


def recommendations(deploy_z, harvest_z, clip_z, totals, rules, mode) -> list[str]:
    msgs = []
    top = sorted(deploy_z, key=lambda z: -z["energy_kj"])[:4]
    if top:
        msgs.append("Deploy priority: " + "; ".join(f"{z['label']} ({z['energy_kj']} kJ)" for z in top) + ".")
    if harvest_z:
        big = sorted(harvest_z, key=lambda z: -z["energy_kj"])[:3]
        msgs.append("Main harvest zones (braking): " + ", ".join(f"{z['label']} ({z['energy_kj']} kJ)" for z in big) + ".")
    if clip_z:
        top_clip = sorted(clip_z, key=lambda z: -z["energy_kj"])[:3]
        msgs.append("Harvest at full throttle (super-clipping) at the " + "; ".join(z["label"] for z in top_clip) +
                    ". Speed is high there, so the energy costs the least lap time and pays off at the next slow exit.")
    if totals["improvement_vs_naive_s"] > 0.005:
        msgs.append(f"Optimised deployment is about {totals['improvement_vs_naive_s']:.2f} s/lap better than "
                    "deploying flat-out from the start of each straight.")
    if totals["value_of_100kj_s"]:
        msgs.append(f"Each extra 100 kJ harvested is worth about {totals['value_of_100kj_s'] * 1000:.0f} ms/lap. "
                    "Lift-and-coast pays off only where it costs less than that.")
    if mode == "quali":
        msgs.append("Qualifying mode: battery starts full and may be emptied, with no energy-neutral constraint.")
    if rules.taper_start_kmh:
        msgs.append(f"{rules.name} rules: deploy power fades above {rules.taper_start_kmh:.0f} km/h, so "
                    "energy goes to acceleration phases, not top speed.")
    return msgs
