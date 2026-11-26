"""Race strategy simulator.

Total race time for a plan = sum over stints of predicted tyre deltas + (stops x pit loss).
Base pace is identical for every plan, so it drops out of the comparison.

Each compound gets a cost table C[s, L]: time lost over a stint that starts on race lap s and
lasts L laps. It is 2-D (not just "per tyre age") because the model knows a lap costs a different
amount early in the race than late on. We enumerate every 0-3 stop plan (all compound orders
and pit laps) with numpy fancy indexing. That is exhaustive, exact for this cost model, and fast.
Constraints:
* the two-compound rule: a dry race must use at least two different dry compounds;
* a minimum stint length;
* a maximum stint length per compound, taken from the longest stints in the data
  (the model can't be trusted beyond them).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

INF = 1e9


@dataclass
class CurrentState:
    """Live mode: where the car is right now."""
    laps_completed: int
    compound: str
    tyre_age: int
    used_compounds: tuple[str, ...] = ()


def cost_table(grid: np.ndarray, total_laps: int, starts: np.ndarray, cap: int) -> np.ndarray:
    """Turn per-lap predictions grid[i, a-1] (stint starting on starts[i], a-th lap) into
    C[s, L] = cumulative loss, indexed by race lap s (1..total_laps) and length L (0..total_laps).
    INF beyond the stint cap or past the chequered flag."""
    C = np.full((total_laps + 2, total_laps + 1), INF)
    C[:, 0] = 0.0
    n_age = min(grid.shape[1], cap)
    cum = np.cumsum(grid[:, :n_age], axis=1)
    for i, s in enumerate(starts):
        max_len = min(n_age, total_laps - s + 1)
        if max_len > 0:
            C[s, 1:max_len + 1] = cum[i, :max_len]
    return C


def tables_from_curves(curves: dict[str, np.ndarray], total_laps: int, cap: int | dict) -> dict[str, np.ndarray]:
    """Cost tables when per-lap cost depends on tyre age only (handy for tests and simple use)."""
    starts = np.arange(1, total_laps + 1)
    out = {}
    for c, curve in curves.items():
        grid = np.tile(np.asarray(curve, dtype=float)[None, :], (len(starts), 1))
        out[c] = cost_table(grid, total_laps, starts, cap[c] if isinstance(cap, dict) else cap)
    return out


@dataclass
class CostModel:
    tables: dict[str, np.ndarray]          # compound -> C[s, L] for fresh tyres
    total_laps: int
    current_row: np.ndarray | None = None  # live mode: cost of L more laps on the current tyre

    def fresh(self, comp: str, start, length) -> np.ndarray:
        C = self.tables[comp]
        start = np.asarray(start)
        length = np.asarray(length)
        ok = (length >= 0) & (length < C.shape[1]) & (start >= 1) & (start < C.shape[0])
        out = np.full(np.broadcast(start, length).shape, INF)
        s, L = np.broadcast_arrays(start, length)
        out[ok] = C[s[ok], L[ok]]
        return out

    def first(self, comp: str, length, start: int) -> np.ndarray:
        if self.current_row is None:
            return self.fresh(comp, start, length)
        length = np.asarray(length)
        ok = (length >= 0) & (length < len(self.current_row))
        out = np.full(length.shape, INF)
        out[ok] = self.current_row[length[ok]]
        return out


def enumerate_strategies(cm: CostModel, pit_loss: float, max_stops: int = 3, min_stint: int = 3,
                         current: CurrentState | None = None, top_k: int = 8) -> list[dict]:
    compounds = list(cm.tables.keys())
    start_lap = (current.laps_completed + 1) if current else 1
    remaining = cm.total_laps - start_lap + 1
    results = []
    for stops in range(0, max_stops + 1):
        if current:
            seqs = [(current.compound,) + rest for rest in itertools.product(compounds, repeat=stops)]
        else:
            seqs = list(itertools.product(compounds, repeat=stops + 1))
        for seq in seqs:
            used = set(seq) | (set(current.used_compounds) if current else set())
            if len(used) < 2:
                continue  # two-compound rule
            best = _best_pit_laps(seq, remaining, start_lap, cm, min_stint, current is not None)
            if best is None:
                continue
            cost, lengths = best
            results.append(_describe(seq, lengths, start_lap, cost + stops * pit_loss, stops))
    results.sort(key=lambda r: r["total_time_loss"])
    for r in results:
        r["gap_to_best"] = round(r["total_time_loss"] - results[0]["total_time_loss"], 2)
    return results[:top_k]


def _best_pit_laps(seq, remaining, start_lap, cm: CostModel, min_stint, live):
    """Exhaustive search over stint lengths for one compound sequence (fancy-indexed grids)."""
    n = len(seq)
    first_min = 0 if live else min_stint
    L = np.arange(0, remaining + 1)

    def first(lengths):
        return np.where(lengths >= first_min, cm.first(seq[0], lengths, start_lap), INF)

    def fresh(comp, start, lengths):
        return np.where(lengths >= min_stint, cm.fresh(comp, start, lengths), INF)

    if n == 1:
        c = float(first(np.array([remaining]))[0])
        return (c, [remaining]) if c < INF / 2 else None
    if n == 2:
        l1 = L
        total = first(l1) + fresh(seq[1], start_lap + l1, remaining - l1)
        i = int(np.argmin(total))
        return (float(total[i]), [int(l1[i]), int(remaining - l1[i])]) if total[i] < INF / 2 else None
    if n == 3:
        l1, l2 = np.meshgrid(L, L, indexing="ij")
        l3 = remaining - l1 - l2
        total = first(l1) + fresh(seq[1], start_lap + l1, l2) + fresh(seq[2], start_lap + l1 + l2, l3)
        i, j = np.unravel_index(int(np.argmin(total)), total.shape)
        return (float(total[i, j]), [int(i), int(j), int(remaining - i - j)]) if total[i, j] < INF / 2 else None
    if n == 4:
        l1, l2, l3 = np.meshgrid(L, L, L, indexing="ij")
        l4 = remaining - l1 - l2 - l3
        total = (first(l1) + fresh(seq[1], start_lap + l1, l2) + fresh(seq[2], start_lap + l1 + l2, l3)
                 + fresh(seq[3], start_lap + l1 + l2 + l3, l4))
        i, j, k = np.unravel_index(int(np.argmin(total)), total.shape)
        if total[i, j, k] >= INF / 2:
            return None
        return float(total[i, j, k]), [int(i), int(j), int(k), int(remaining - i - j - k)]
    raise ValueError("max 3 stops supported")


def _describe(seq, lengths, start_lap, total, stops) -> dict:
    stints, lap = [], start_lap
    for comp, n in zip(seq, lengths):
        stints.append({"compound": comp, "start_lap": lap, "end_lap": lap + n - 1, "laps": n})
        lap += n
    pit_laps = [s["end_lap"] for s in stints[:-1]]
    return {"stops": stops, "sequence": list(seq), "stints": stints, "pit_laps": pit_laps,
            "total_time_loss": round(float(total), 2)}


def plan_cost(seq, lengths, cm: CostModel, pit_loss: float, start_lap: int = 1) -> float:
    total = float(cm.first(seq[0], np.array([lengths[0]]), start_lap)[0])
    lap = start_lap + lengths[0]
    for comp, n in zip(seq[1:], lengths[1:]):
        total += float(cm.fresh(comp, lap, n))
        lap += n
    return total + (len(seq) - 1) * pit_loss


def pit_windows(best: dict, cm: CostModel, pit_loss: float, tolerance: float = 0.5,
                current: CurrentState | None = None, min_stint: int = 3) -> list[dict]:
    """For each stop: the range of laps where pitting costs at most `tolerance` seconds more,
    moving only that stop (the next stint absorbs the change)."""
    seq = best["sequence"]
    lengths = [s["laps"] for s in best["stints"]]
    start_lap = best["stints"][0]["start_lap"]
    base = plan_cost(seq, lengths, cm, pit_loss, start_lap)
    windows = []
    for i, pit_lap in enumerate(best["pit_laps"]):
        ok = []
        for shift in range(-15, 16):
            ln = list(lengths)
            ln[i] += shift
            ln[i + 1] -= shift
            if ln[i + 1] < min_stint or ln[i] < (0 if (current and i == 0) else min_stint):
                continue
            if plan_cost(seq, ln, cm, pit_loss, start_lap) <= base + tolerance:
                ok.append(pit_lap + shift)
        windows.append({"stop": i + 1, "optimal_lap": pit_lap,
                        "earliest": min(ok) if ok else pit_lap, "latest": max(ok) if ok else pit_lap})
    return windows


def recommendation_text(strategies: list[dict], windows: list[dict], current: CurrentState | None) -> list[str]:
    if not strategies:
        return ["No valid strategy found: check race length and compounds."]
    best = strategies[0]
    seq = " → ".join(best["sequence"])
    msgs = []
    if current:
        if best["stops"] == 0:
            msgs.append(f"Stay out to the flag on the {current.compound}s.")
        else:
            next_pit = best["pit_laps"][0]
            laps_to_go = next_pit - current.laps_completed
            nxt = best["sequence"][1]
            w = windows[0]
            if laps_to_go <= 0:
                msgs.append(f"BOX THIS LAP for {nxt}.")
            else:
                msgs.append(f"Extend {laps_to_go} more lap(s): box on lap {next_pit} for {nxt} "
                            f"(window laps {w['earliest']}–{w['latest']}).")
    else:
        stops = "no-stop" if best["stops"] == 0 else f"{best['stops']}-stop"
        pits = ", ".join(f"lap {w['optimal_lap']} (window {w['earliest']}–{w['latest']})" for w in windows)
        msgs.append(f"Fastest plan: {stops} {seq}, pit {pits}.")
    alt = next((s for s in strategies[1:] if s["stops"] != best["stops"]), None)
    if alt:
        msgs.append(f"Best {alt['stops']}-stop alternative ({' → '.join(alt['sequence'])}) is "
                    f"{alt['gap_to_best']:.1f} s slower. Consider it if a safety car cuts the pit loss.")
    return msgs
