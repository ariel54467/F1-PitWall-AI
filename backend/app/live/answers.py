"""Two-way radio: what the engineer answers when you ask, from the Live page or a wheel button.

In the game's controls settings any wheel or pad button can be mapped to "UDP Action 1" to
"UDP Action 12". The game does nothing else with them: it just sends a BUTN event with the
buttons held, so a pit wall app can listen. WHEEL says which question each action asks ("quiet"
switches the radio, "talk" opens the microphone on the Live page: see talk.py).

Every answer is (text, spoken): the full line for the screen and a short one for the voice.
"""
from __future__ import annotations

from app.live.coach import BRAKE_HOT_C, TYRE_COLD_C, TYRE_HOT_C
from app.live.team import championship, standings_line

WHEEL = ("plan", "gaps", "tyres", "pace", "fuel", "weather", "team", "repeat", "quiet", "talk")   # UDP Action 1, 2, ...
TOPICS = set(WHEEL)
UDP_ACTION_1 = 0x00100000        # the BUTN flag of UDP Action 1; Action n is this shifted left by n - 1
WHEEL_NAMES = {"FL": "front-left", "FR": "front-right", "RL": "rear-left", "RR": "rear-right"}


def pressed_actions(before: int, now: int) -> list[int]:
    """UDP Action numbers (1-12) pressed between two button states."""
    down = now & ~before
    return [k + 1 for k in range(12) if down & (UDP_ACTION_1 << k)]


def _lap(t: float | None) -> str:
    return "–" if t is None else f"{int(t // 60)}:{t % 60:06.3f}"


def _say_lap(t: float) -> str:
    return f"{int(t // 60)} {t % 60:04.1f}"


def _plural(compound: str | None) -> str:
    return f"{compound.lower()}s" if compound else "tyres"


def _tyres(c: dict) -> str:
    if not c.get("compound"):
        return ""
    age = c.get("tyre_age") or 0
    return f"{'new' if age <= 1 else f'{age}-lap-old'} {_plural(c.get('compound'))}"


def _pace_vs(me: dict, other: dict) -> tuple[str, str]:
    """'you're 0.3 s a lap quicker' (and the spoken version), from the median of the last 3 laps."""
    if not me.get("pace") or not other.get("pace"):
        return "", ""
    d = other["pace"] - me["pace"]          # > 0: you're quicker
    if abs(d) < 0.1:
        return "same pace as you", "same pace"
    if d > 0:
        return f"you're {d:.1f} s a lap quicker", f"you're {d:.1f} quicker"
    return f"{-d:.1f} s a lap quicker than you", f"they're {-d:.1f} quicker"


def _gap_between(cars: list[dict], front: int, back: int) -> float | None:
    """Seconds from the car in P`front` to the car in P`back` (gap_ahead added up)."""
    by_pos = {c["position"]: c for c in cars}
    gaps = [(by_pos.get(p) or {}).get("gap_ahead") for p in range(front + 1, back + 1)]
    return round(sum(gaps), 1) if gaps and all(g is not None for g in gaps) else None


def plan(eng, snap: dict) -> tuple[str, str]:
    ctx, car = snap.get("context") or {}, snap.get("car") or {}
    if not ctx.get("is_race"):
        return ("No pit strategy in this session: I'm coaching your laps.",) * 2
    s = eng.strategy
    if not s or not s.get("call"):
        why = (s or {}).get("reason") or "It comes after your first lap."
        return f"No plan yet. {why}", "No plan yet."
    c = s["call"]
    comp = c.get("compound")
    for_comp = f" for {comp}" if comp else ""
    name = "Your plan" if c.get("driver") else "Plan A"
    if c["kind"] == "box":
        text, spoken = f"Box this lap{for_comp}.", f"Box this lap. {_plural(comp).capitalize()}."
    elif c["kind"] == "stay":
        n = c.get("laps_to_go")
        win = c.get("window")
        text = (f"{name}: box on lap {c['lap']}{for_comp}, {n} lap{'' if n == 1 else 's'} from now"
                + (f" (window laps {win[0]}–{win[1]})." if win else "."))
        spoken = f"{name}. Box lap {c['lap']}, {_plural(comp)}. {n} to go."
    else:
        text = f"No more stops: to the flag on the {_plural(car.get('compound') or comp)}."
        spoken = "No more stops. To the flag."
    alts = s.get("alternatives") or []
    if alts:
        a = alts[0]
        what = f"{a['stops']}-stop" if a["stops"] else "no stop"
        text += f" Plan B: {what} ({' → '.join(a['sequence'])}), {a['gap_to_best']:.1f} s slower."
    wear = s.get("wear") or {}
    if wear.get("laps_left") is not None and c["kind"] != "box":
        text += f" These tyres have about {wear['laps_left']} more laps to {wear['limit_pct']:.0f}% wear."
    return text, spoken


def gaps(eng, snap: dict) -> tuple[str, str]:
    cars = snap.get("cars") or []
    by_index = {c["index"]: c for c in cars}
    me = by_index.get(snap.get("player"))
    car = snap.get("car") or {}
    ctx = snap.get("context") or {}
    if not me or not me.get("position"):
        return ("No timing yet.",) * 2
    if not ctx.get("is_race"):
        best = eng.laps.get(eng.best) if eng.best is not None else None
        text = f"P{me['position']} in {ctx.get('session', 'the session')}" + (f", best {_lap(best['time'])}." if best else ".")
        return text, f"P{me['position']}."
    mate_i = snap.get("teammate")
    by_pos = {c["position"]: c for c in cars if not c.get("retired")}
    pos = me["position"]
    ahead, behind = by_pos.get(pos - 1), by_pos.get(pos + 1)
    text, spoken = [f"P{pos}" + (f", lap {car['lap']}." if car.get("lap") else ".")], [f"P{pos}."]
    if pos == 1:
        text.append("You're leading.")
        spoken.append("Leading.")
    elif ahead and me.get("gap_ahead") is not None:
        who = ahead["name"] + (" (your teammate)" if ahead["index"] == mate_i else "")
        pace, pace_s = _pace_vs(me, ahead)
        tyres = _tyres(ahead)
        text.append(f"{who} ahead by {me['gap_ahead']:.1f} s" + (f" on {tyres}" if tyres else "")
                    + (f", {pace}." if pace else "."))
        spoken.append(f"{ahead['name']} ahead, {me['gap_ahead']:.1f}." + (f" {pace_s.capitalize()}." if pace_s else ""))
    if behind and behind.get("gap_ahead") is not None:
        who = behind["name"] + (" (your teammate)" if behind["index"] == mate_i else "")
        pace, pace_s = _pace_vs(me, behind)
        tyres = _tyres(behind)
        text.append(f"{who} behind by {behind['gap_ahead']:.1f} s" + (f" on {tyres}" if tyres else "")
                    + (f", {pace}." if pace else "."))
        spoken.append(f"{behind['name']} behind, {behind['gap_ahead']:.1f}." + (f" {pace_s.capitalize()}." if pace_s else ""))
    elif not behind:
        text.append("Nobody behind.")
    return " ".join(text), " ".join(spoken)


def tyres(eng, snap: dict) -> tuple[str, str]:
    car = snap.get("car") or {}
    comp, age = car.get("compound"), car.get("tyre_age") or 0
    name = _plural(comp).capitalize()
    text, spoken = ([f"{name}, new."], [f"{name}, new."]) if age <= 1 else ([f"{name}, {age} laps old."], [f"{name}, {age} laps."])
    wear = car.get("tyre_wear")
    if wear:
        w = max(wear, key=wear.get)
        s = (eng.strategy or {}).get("wear") or {}
        left = f", about {s['laps_left']} more laps to {s['limit_pct']:.0f}%" if s.get("laps_left") is not None else ""
        text.append(f"Wear: worst is the {WHEEL_NAMES[w]} at {wear[w]:.0f}%{left}.")
        spoken.append(f"{WHEEL_NAMES[w].capitalize()} {wear[w]:.0f} percent.")
    inner = car.get("tyre_inner")
    if inner:
        front, rear = (inner["FL"] + inner["FR"]) / 2, (inner["RL"] + inner["RR"]) / 2
        hot = [n for n, v in (("fronts", front), ("rears", rear)) if v > TYRE_HOT_C]
        cold = max(front, rear) < TYRE_COLD_C
        verdict = f"{' and '.join(hot)} too hot" if hot else "too cold, keep working them" if cold else "in the window"
        text.append(f"Core temperatures: fronts {front:.0f} °C, rears {rear:.0f} °C: {verdict}.")
        spoken.append(f"Fronts {front:.0f}, rears {rear:.0f}. {verdict.capitalize()}.")
    brakes = car.get("brake_temp")
    if brakes:
        b = max(brakes, key=brakes.get)
        if brakes[b] > BRAKE_HOT_C:
            text.append(f"The {WHEEL_NAMES[b]} brake is hot: {brakes[b]:.0f} °C. Lift and coast before the big stops.")
            spoken.append("Brakes hot. Lift and coast.")
    return " ".join(text), " ".join(spoken)


def pace(eng, snap: dict) -> tuple[str, str]:
    with eng.lock:
        laps = [r for r in eng.laps.values() if r["complete"] and not r["pit"]]
        best = eng.laps.get(eng.best) if eng.best is not None else None
        ideal = eng.ideal
    if not laps:
        return ("No timed lap yet.",) * 2
    last = max(laps, key=lambda r: r["lap"])
    text, spoken = [f"Last lap {_lap(last['time'])}"], [f"Last lap {_say_lap(last['time'])}"]
    if best and best is not last:
        d = last["time"] - best["time"]
        text[0] += f", {d:+.3f} s to your best ({_lap(best['time'])}, lap {best['lap']})."
        spoken[0] += f", {'plus' if d >= 0 else 'minus'} {abs(d):.1f}."
    else:
        text[0] += ": your best so far."
        spoken[0] += ". Your best."
    if ideal and best and best["time"] - ideal >= 0.05:
        text.append(f"Your best corners add up to {_lap(ideal)}: {best['time'] - ideal:.2f} s still on the table.")
    if last.get("tip") and best is not last:
        text.append(f"Most time lost: {last['tip']}")
    cars = snap.get("cars") or []
    me = next((c for c in cars if c["index"] == snap.get("player")), None)
    if (snap.get("context") or {}).get("is_race") and me and me.get("pace"):
        by_pos = {c["position"]: c for c in cars}
        ahead = by_pos.get(me["position"] - 1)
        if ahead and ahead.get("pace"):
            p, p_s = _pace_vs(me, ahead)
            if p:
                text.append(f"Against {ahead['name']} ahead: {p}.")
                spoken.append(f"Against {ahead['name']}, {p_s}.")
    return " ".join(text), " ".join(spoken)


def fuel(eng, snap: dict) -> tuple[str, str]:
    car = snap.get("car") or {}
    text, spoken = [], []
    fl = car.get("fuel_laps")
    if fl is not None:
        if fl < -0.2:
            text.append(f"Fuel: {abs(fl):.1f} laps short on the MFD. Lift and coast into the big stops.")
            spoken.append(f"Fuel {abs(fl):.1f} laps short. Lift and coast.")
        else:
            text.append(f"Fuel is fine: {fl:+.1f} laps on the MFD" + (f", {car['fuel_kg']:.1f} kg in the car." if car.get("fuel_kg") is not None else "."))
            spoken.append("Fuel is fine.")
    ers = car.get("ers_pct")
    if ers is not None:
        mode = f", {car['ers_mode'].lower()} mode" if car.get("ers_mode") else ""
        tip = " Let it recharge before you attack." if ers < 15 else " Plenty to attack with." if ers > 70 else ""
        text.append(f"Battery {ers:.0f}%{mode}.{tip}")
        spoken.append(f"Battery {ers:.0f} percent.")
    return (" ".join(text), " ".join(spoken)) if text else ("No fuel data from the game yet.",) * 2


def weather(eng, snap: dict) -> tuple[str, str]:
    ctx, info = snap.get("context") or {}, snap.get("info") or {}
    now = info.get("weather") or "Unknown"
    temps = f", track {ctx['track_temp']} °C, air {ctx['air_temp']} °C" if ctx.get("track_temp") is not None else ""
    text, spoken = [f"{now}{temps}."], [f"{now}. Track {ctx.get('track_temp')}." if ctx.get("track_temp") is not None else f"{now}."]
    ahead = [f for f in info.get("forecast") or [] if f["minutes"] > 0]
    rain = next((f for f in ahead if f["rain"] >= 40 or f.get("code", 0) >= 3), None)
    if rain:
        text.append(f"{rain['weather']} expected in about {rain['minutes']} minutes ({rain['rain']}% chance).")
        spoken.append(f"{rain['weather']} in {rain['minutes']} minutes, {rain['rain']} percent.")
    elif ahead:
        until = max(f["minutes"] for f in ahead)
        text.append(f"Dry for at least the next {until} minutes.")
        spoken.append(f"Dry for {until} minutes.")
    return " ".join(text), " ".join(spoken)


def team(eng, snap: dict) -> tuple[str, str]:
    cars = snap.get("cars") or []
    by_index = {c["index"]: c for c in cars}
    me = by_index.get(snap.get("player"))
    mate = by_index.get(snap.get("teammate")) if snap.get("teammate") is not None else None
    if not me:
        return ("No timing yet.",) * 2
    text, spoken = [], []
    if mate:
        lo, hi = sorted((me["position"], mate["position"]))
        gap = _gap_between(cars, lo, hi)
        where = ("ahead of you" if mate["position"] < me["position"] else "behind you") + (f" by {gap:.1f} s" if gap is not None else "")
        state = " (retired)" if mate.get("retired") else " (in the pits)" if mate.get("in_pit") else ""
        tyres = _tyres(mate)
        text.append(f"{mate['name']} is P{mate['position']}{state}, {where}" + (f", on {tyres}" if tyres else "")
                    + f", {mate['stops']} stop{'' if mate['stops'] == 1 else 's'}.")
        spoken.append(f"{mate['name']} P{mate['position']}.")
    else:
        text.append("No teammate in this session.")
    if (snap.get("context") or {}).get("is_race") and eng.team.priority != "off":
        line = standings_line(championship(cars, me, mate, eng.team), mate["name"] if mate else None, eng.team)
        text.append(line)
        spoken.append(line)
    return " ".join(text), " ".join(spoken)


ANSWERS = {"plan": plan, "gaps": gaps, "tyres": tyres, "pace": pace, "fuel": fuel, "weather": weather, "team": team}
