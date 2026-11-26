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
    sc_now: bool = False     # a safety car / VSC is out right now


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


def deficit_table(grid: np.ndarray, total_laps: int, starts: np.ndarray, cap: int) -> np.ndarray:
    """D[s, L] = how much slower the last (L-th) lap of a stint starting on lap s is than a lap on
    a NEW tyre of the same compound on that same race lap.

    This is what the undercut feeds on: a rival who stops a lap earlier runs that lap on new
    tyres while you are still on worn ones, so the wearier your tyres when you stop, the more
    time a stop just before yours can take from you. (Comparing with the stint's own first lap
    instead would mix in fuel burn and track evolution between the two laps.)"""
    D = np.zeros((total_laps + 2, total_laps + 1))
    n_age = min(grid.shape[1], cap)
    new_on_lap = dict(zip((int(s) for s in starts), grid[:, 0]))   # first lap of a stint starting there
    for i, s in enumerate(starts):
        max_len = min(n_age, total_laps - s + 1)
        if max_len > 0:
            laps = s + np.arange(max_len)
            fresh = np.array([new_on_lap.get(int(lap), grid[i, 0]) for lap in laps])
            D[s, 1:max_len + 1] = np.maximum(0.0, grid[i, :max_len] - fresh)
    return D


def tables_from_curves(curves: dict[str, np.ndarray], total_laps: int, cap: int | dict) -> dict[str, np.ndarray]:
    """Cost tables when per-lap cost depends on tyre age only (handy for tests and simple use)."""
    starts = np.arange(1, total_laps + 1)
    out = {}
    for c, curve in curves.items():
        grid = np.tile(np.asarray(curve, dtype=float)[None, :], (len(starts), 1))
        out[c] = cost_table(grid, total_laps, starts, cap[c] if isinstance(cap, dict) else cap)
    return out


def _lookup(T: np.ndarray, start, length, fill: float) -> np.ndarray:
    start, length = np.asarray(start), np.asarray(length)
    ok = (length >= 0) & (length < T.shape[1]) & (start >= 1) & (start < T.shape[0])
    out = np.full(np.broadcast(start, length).shape, fill, dtype=float)
    s, L = np.broadcast_arrays(start, length)
    out[ok] = T[s[ok], L[ok]]
    return out


@dataclass
class CostModel:
    tables: dict[str, np.ndarray]          # compound -> C[s, L] for fresh tyres
    total_laps: int
    current_row: np.ndarray | None = None  # live mode: cost of L more laps on the current tyre
    deficits: dict[str, np.ndarray] | None = None    # compound -> D[s, L], see deficit_table
    current_deficit: np.ndarray | None = None        # live mode: D for L more laps on the current tyre
    undercut: float = 0.0   # expected seconds lost to undercuts per second of tyre deficit at a stop
    # Undercut pressure on the first stop only. That is where the field is closest and undercuts
    # are fought; charging every stop instead pushed middle stints down to the minimum length.
    undercut_first_only: bool = True

    def fresh(self, comp: str, start, length, stop_after: bool = False) -> np.ndarray:
        """Cost of fresh-tyre stints. stop_after: the stint ends in a pit stop (not at the flag),
        so it also carries the undercut exposure of stopping on tyres that worn."""
        out = _lookup(self.tables[comp], start, length, INF)
        if stop_after and self.undercut and self.deficits is not None:
            out = out + self.undercut * _lookup(self.deficits[comp], start, length, 0.0)
        return out

    def first(self, comp: str, length, start: int, stop_after: bool = False) -> np.ndarray:
        if self.current_row is None:
            return self.fresh(comp, start, length, stop_after)
        length = np.asarray(length)
        ok = (length >= 0) & (length < len(self.current_row))
        out = np.full(length.shape, INF)
        out[ok] = self.current_row[length[ok]]
        if stop_after and self.undercut and self.current_deficit is not None:
            pen = np.zeros(length.shape)
            ok = (length >= 0) & (length < len(self.current_deficit))
            pen[ok] = self.current_deficit[length[ok]]
            out = out + self.undercut * pen
        return out

    def stint(self, comp: str, start: int, length: int, stop_after: bool, first: bool = False) -> float:
        """Scalar version of first()/fresh() for the race simulation's inner loop."""
        if first and self.current_row is not None:
            if not 0 <= length < len(self.current_row):
                return INF
            v = float(self.current_row[length])
            if stop_after and self.undercut and self.current_deficit is not None and length < len(self.current_deficit):
                v += self.undercut * float(self.current_deficit[length])
            return v
        C = self.tables[comp]
        if not (0 <= length < C.shape[1] and 1 <= start < C.shape[0]):
            return INF
        v = float(C[start, length])
        if stop_after and self.undercut and self.deficits is not None:
            v += self.undercut * float(self.deficits[comp][start, length])
        return v


def enumerate_strategies(cm: CostModel, pit_loss: float, max_stops: int = 3, min_stint: int = 3,
                         current: CurrentState | None = None, top_k: int = 30) -> list[dict]:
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
    # Always keep the best plan for each number of stops, then fill up with the next best overall.
    # Compound order changes the cost very little, so a plain top-k is often just re-orderings of
    # one plan, hiding the 1- vs 2-stop trade-off a strategist needs when a safety car comes out.
    picked = list({r["stops"]: r for r in reversed(results)}.values())[:top_k]
    chosen = {id(r) for r in picked}
    picked += [r for r in results if id(r) not in chosen][:max(0, top_k - len(picked))]
    return sorted(picked, key=lambda r: r["total_time_loss"])


def _best_pit_laps(seq, remaining, start_lap, cm: CostModel, min_stint, live):
    """Exhaustive search over stint lengths for one compound sequence (fancy-indexed grids)."""
    n = len(seq)
    first_min = 0 if live else min_stint
    L = np.arange(0, remaining + 1)

    def first(lengths):
        return np.where(lengths >= first_min, cm.first(seq[0], lengths, start_lap, stop_after=n > 1), INF)

    def fresh(comp, start, lengths, stop_after=False):   # later stints: pressure only if not first-only
        return np.where(lengths >= min_stint, cm.fresh(comp, start, lengths, stop_after and not cm.undercut_first_only), INF)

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
        total = first(l1) + fresh(seq[1], start_lap + l1, l2, True) + fresh(seq[2], start_lap + l1 + l2, l3)
        i, j = np.unravel_index(int(np.argmin(total)), total.shape)
        return (float(total[i, j]), [int(i), int(j), int(remaining - i - j)]) if total[i, j] < INF / 2 else None
    if n == 4:
        l1, l2, l3 = np.meshgrid(L, L, L, indexing="ij")
        l4 = remaining - l1 - l2 - l3
        total = (first(l1) + fresh(seq[1], start_lap + l1, l2, True) + fresh(seq[2], start_lap + l1 + l2, l3, True)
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


def plan_cost(seq, lengths, cm: CostModel, pit_loss: float, start_lap: int = 1,
              stop_losses: list[float] | None = None) -> float:
    """Cost of one plan: stints (with undercut exposure on those ending in a stop) + pit losses.
    stop_losses overrides the loss of each stop (e.g. a cheap stop under a safety car)."""
    k = len(seq)
    total = cm.stint(seq[0], start_lap, int(lengths[0]), k > 1, first=True)
    lap = start_lap + int(lengths[0])
    for j in range(1, k):
        total += cm.stint(seq[j], lap, int(lengths[j]), j < k - 1 and not cm.undercut_first_only)
        lap += int(lengths[j])
    return total + float(sum(stop_losses) if stop_losses is not None else (k - 1) * pit_loss)


def pit_windows(best: dict, cm: CostModel, pit_loss: float, tolerance: float = 0.5,
                current: CurrentState | None = None, min_stint: int = 3, span: int = 15) -> list[dict]:
    """For each stop: the range of laps where pitting costs at most `tolerance` seconds more,
    moving only that stop (the next stint absorbs the change). `curve` has the cost of every
    feasible pit lap within `span` laps of the optimum, relative to the optimum."""
    seq = best["sequence"]
    lengths = [s["laps"] for s in best["stints"]]
    start_lap = best["stints"][0]["start_lap"]
    base = plan_cost(seq, lengths, cm, pit_loss, start_lap)
    windows = []
    for i, pit_lap in enumerate(best["pit_laps"]):
        ok, curve = [], []
        for shift in range(-span, span + 1):
            ln = list(lengths)
            ln[i] += shift
            ln[i + 1] -= shift
            if ln[i + 1] < min_stint or ln[i] < (0 if (current and i == 0) else min_stint):
                continue
            cost = plan_cost(seq, ln, cm, pit_loss, start_lap)
            if cost >= INF / 2:
                continue
            curve.append({"lap": pit_lap + shift, "delta": round(cost - base, 3)})
            if cost <= base + tolerance:
                ok.append(pit_lap + shift)
        windows.append({"stop": i + 1, "optimal_lap": pit_lap,
                        "earliest": min(ok) if ok else pit_lap, "latest": max(ok) if ok else pit_lap,
                        "curve": curve})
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
        name = "no-stop" if alt["stops"] == 0 else f"{alt['stops']}-stop"
        why = ("a safety car or VSC makes the extra stop cheap" if alt["stops"] > best["stops"] else
               "overtaking is hard here and track position is worth more than fresher tyres")
        msgs.append(f"Best {name} alternative ({' → '.join(alt['sequence'])}) is "
                    f"{alt['gap_to_best']:.1f} s slower. Consider it if {why}.")
    return msgs


# --------------------------------------------------------------------------- safety cars
@dataclass
class SafetyCarModel:
    """How a circuit gets neutralised (see features.safety_car_stats / pit_loss_neutralised)."""
    lap1: float                       # chance of a SC/VSC starting on lap 1
    per_lap: float                    # chance of one starting on any later lap
    vsc_share: float                  # share of neutralisations that are VSCs (rest: SC / red flag)
    durations: dict[str, list[int]]   # observed lengths in laps, per type
    cheap: dict[str, float]           # pit loss in the first laps of a SC/VSC, as a fraction of green
    cheap_laps: int = 2               # ...for this many laps; after that a stop costs about as usual
    chance_any: float = 0.0           # share of races with at least one (for display)


def draw_neutralisations(rng: np.random.Generator, total_laps: int, sc: SafetyCarModel) -> list[tuple[int, int, str]]:
    """One simulated race's SC/VSC periods: (start lap, laps, type)."""
    def one(lap: int) -> tuple[int, int, str]:
        kind = "VSC" if rng.random() < sc.vsc_share else "SC"
        return lap, int(rng.choice(sc.durations[kind])), kind

    events, lap = [], 2
    if rng.random() < sc.lap1:
        events.append(one(1))
        lap = 1 + events[0][1]
    while sc.per_lap > 0:
        lap += int(rng.geometric(sc.per_lap)) - 1      # laps until the next one starts
        if lap > total_laps:
            break
        events.append(one(lap))
        lap += events[-1][1]
    return events


def _race_plan(seq, lengths, start, events, cm: CostModel, pit_loss: float, sc: SafetyCarModel,
               min_stint: int) -> float:
    """Race one plan through one set of neutralisations, reacting like a pit wall would: when a
    SC/VSC starts while a stop is still to come, box in its first cheap laps if that beats
    sticking to the plan (the next stint absorbs the change; stint limits still apply)."""
    lengths, k = list(lengths), len(seq)
    losses = [pit_loss] * (k - 1)
    done = 0
    for e0, _, kind in events:
        while done < k - 1 and start + sum(lengths[:done + 1]) - 1 < e0:
            done += 1                     # stops already made before this neutralisation
        if done >= k - 1:
            break
        i = done
        stint_start = start + sum(lengths[:i])
        next_end = start + sum(lengths[:i + 2]) - 1
        cheap = sc.cheap.get(kind, 1.0) * pit_loss
        best = plan_cost(seq, lengths, cm, pit_loss, start, losses)
        choice = None
        for lap in range(e0, min(e0 + sc.cheap_laps, cm.total_laps)):
            li, lj = lap - stint_start + 1, next_end - lap
            if li < min_stint or lj < min_stint:
                continue
            trial, trial_losses = list(lengths), list(losses)
            trial[i], trial[i + 1], trial_losses[i] = li, lj, cheap
            c = plan_cost(seq, trial, cm, pit_loss, start, trial_losses)
            if c < best:
                best, choice = c, (li, lj)
        if choice:
            lengths[i], lengths[i + 1] = choice
            losses[i] = cheap
            done = i + 1
    return plan_cost(seq, lengths, cm, pit_loss, start, losses)


def simulate_safety_cars(cm: CostModel, plans: list[dict], pit_loss: float, sc: SafetyCarModel,
                         n_races: int = 1000, seed: int = 0, min_stint: int = 3) -> dict:
    """Score candidate plans over simulated races with this circuit's safety cars and VSCs.

    Every plan races the same simulated races (common random numbers, fixed seed, so the answer
    is repeatable). Returns, per plan: expected time lost, the 10th-90th percentile, and in how
    many races it was the fastest of the candidates."""
    rng = np.random.default_rng(seed)
    races = [draw_neutralisations(rng, cm.total_laps, sc) for _ in range(n_races)]
    costs = np.empty((len(plans), n_races))
    for p, plan in enumerate(plans):
        seq = plan["sequence"]
        lengths = [s["laps"] for s in plan["stints"]]
        start = plan["stints"][0]["start_lap"]
        base = plan_cost(seq, lengths, cm, pit_loss, start)
        for r, events in enumerate(races):
            costs[p, r] = _race_plan(seq, lengths, start, events, cm, pit_loss, sc, min_stint) if events else base
    winner = costs.argmin(axis=0)
    out = [{"sequence": plan["sequence"], "stops": plan["stops"], "pit_laps": plan["pit_laps"],
            "expected_loss": round(float(costs[p].mean()), 2), "win_rate": round(float((winner == p).mean()), 3),
            "p10": round(float(np.percentile(costs[p], 10)), 1), "p90": round(float(np.percentile(costs[p], 90)), 1)}
           for p, plan in enumerate(plans)]
    out.sort(key=lambda d: d["expected_loss"])
    for d in out:
        d["expected_gap"] = round(d["expected_loss"] - out[0]["expected_loss"], 2)
    return {"races": n_races, "sc_chance": sc.chance_any, "plans": out,
            "races_with_neutralisation": round(float(np.mean([bool(e) for e in races])), 3)}


def distinct_plans(strategies: list[dict], limit: int = 6) -> list[dict]:
    """The best plan of each pit-lap pattern (compound re-orderings of one plan are one entry),
    always keeping the best plan of every stop count."""
    seen, out = set(), []
    for s in strategies:
        key = (s["stops"], tuple(s["pit_laps"]))
        if key not in seen:
            seen.add(key)
            out.append(s)
    keep = list({s["stops"]: s for s in reversed(out)}.values())
    rest = [s for s in out if s not in keep]
    return sorted(keep + rest[:max(0, limit - len(keep))], key=lambda s: s["total_time_loss"])
