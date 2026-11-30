"""Racing as a team: points as they stand, the championship picture and team orders.

A real pit wall races two cars and two championships: the constructors' (both cars' points)
and the drivers' (which can favour one driver). The game says who the teammate is and where
every car is, with gaps, tyres and lap times, but not the championship standings, so those
come from TeamSettings (typed in on the Live page).

team_calls() is the pit wall's read of the two cars on track. Each call has a stable `code`
so the engineer can say it once and repeat it only if the situation persists.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

RACE_POINTS = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]
SPRINT_POINTS = [8, 7, 6, 5, 4, 3, 2, 1]
Priority = Literal["team", "me", "teammate", "off"]

FASTER_S = 0.25        # a car this much quicker a lap (median of the last 3) is worth letting by
CLOSE_S = 1.0          # "right behind": within DRS range
ATTACK_S = 2.5         # a car ahead this close can be attacked by a faster teammate
QUIET_S = 1.5          # no other car this close: the two team cars are racing only each other


@dataclass
class TeamSettings:
    """Who the team races for, and the championship as it stands before this race."""
    priority: Priority = "team"       # team: constructors' points first; me / teammate: that driver's title
    sprint: bool = False              # this race scores sprint points
    my_points: float | None = None
    teammate_points: float | None = None
    rival_driver: str | None = None   # the drivers' title rival, by the name the game shows
    rival_driver_points: float | None = None
    team_points: float | None = None
    rival_team: str | None = None     # the constructors' title rival, by team name
    rival_team_points: float | None = None

    def dict(self) -> dict:
        return asdict(self)


def race_points(position: int | None, sprint: bool = False) -> int:
    table = SPRINT_POINTS if sprint else RACE_POINTS
    return table[position - 1] if position and 1 <= position <= len(table) else 0


def _find(cars: list[dict], name: str | None) -> dict | None:
    if not name:
        return None
    name = name.strip().lower()
    return next((c for c in cars if (c.get("name") or "").lower() == name), None)


def championship(cars: list[dict], me: dict | None, mate: dict | None, s: TeamSettings) -> dict:
    """Points this race as the order stands now, and where that leaves both championships."""
    pts = lambda c: race_points(c["position"], s.sprint) if c and not c.get("retired") else 0  # noqa: E731
    out = {"me": pts(me), "teammate": pts(mate) if mate else None}
    out["team"] = out["me"] + (out["teammate"] or 0)
    rival = _find(cars, s.rival_driver)
    if rival is not None:
        out["rival_driver"] = {"name": rival["name"], "position": rival["position"], "points": pts(rival)}
    if s.rival_team:
        rivals = [c for c in cars if c.get("team") == s.rival_team]
        out["rival_team"] = {"name": s.rival_team, "points": sum(pts(c) for c in rivals),
                             "positions": [c["position"] for c in rivals]}
    if s.my_points is not None and rival is not None and s.rival_driver_points is not None:
        out["wdc_gap"] = round(s.my_points + out["me"] - (s.rival_driver_points + out["rival_driver"]["points"]), 1)
    if s.teammate_points is not None and mate and rival is not None and s.rival_driver_points is not None:
        out["teammate_wdc_gap"] = round(s.teammate_points + (out["teammate"] or 0)
                                        - (s.rival_driver_points + out["rival_driver"]["points"]), 1)
    if s.team_points is not None and "rival_team" in out and s.rival_team_points is not None:
        out["wcc_gap"] = round(s.team_points + out["team"] - (s.rival_team_points + out["rival_team"]["points"]), 1)
    return out


def standings_line(c: dict, mate_name: str | None, s: TeamSettings) -> str:
    """'As it stands' radio line from championship()."""
    parts = [f"As it stands you score {c['me']}"]
    if c.get("teammate") is not None and mate_name:
        parts[0] += f" and {mate_name} {c['teammate']}: {c['team']} for the team"
    parts[0] += "."
    if "wdc_gap" in c:
        g = c["wdc_gap"]
        parts.append(f"Drivers' title: {'+' if g >= 0 else ''}{g:g} on {c['rival_driver']['name']}.")
    elif "teammate_wdc_gap" in c and s.priority == "teammate":
        g = c["teammate_wdc_gap"]
        parts.append(f"{mate_name}'s title fight: {'+' if g >= 0 else ''}{g:g} on {c['rival_driver']['name']}.")
    if "wcc_gap" in c:
        g = c["wcc_gap"]
        parts.append(f"Constructors': {'+' if g >= 0 else ''}{g:g} on {c['rival_team']['name']}.")
    return " ".join(parts)


def _call(code: str, priority: str, text: str, say: str | None = None) -> dict:
    return {"code": code, "priority": priority, "text": text, "say": say or text}


def team_calls(cars: list[dict], me: dict | None, mate: dict | None, s: TeamSettings,
               laps_left: int | None = None) -> list[dict]:
    """Team orders and team-race advice for this moment of a race (empty when there's nothing to
    say). cars: the classified running order (game.LiveRecorder.car_view dicts)."""
    if s.priority == "off" or not me or not me.get("position") or me.get("in_pit"):
        return []
    by_pos = {c["position"]: c for c in cars if not c.get("retired")}
    ahead, behind = by_pos.get(me["position"] - 1), by_pos.get(me["position"] + 1)
    gap_behind = behind["gap_ahead"] if behind else None
    calls: list[dict] = []
    title_rival = _find(cars, s.rival_driver)

    if mate and not mate.get("retired") and not mate.get("in_pit"):
        pace = (me["pace"] - mate["pace"]) if me.get("pace") and mate.get("pace") else None  # >0: teammate quicker
        name = mate["name"]
        if behind is mate and gap_behind is not None and gap_behind < CLOSE_S:
            target = ahead if ahead and ahead is not mate and (me.get("gap_ahead") or 99) < ATTACK_S else None
            if s.priority == "teammate":
                calls.append(_call("swap", "urgent", f"Team order: let {name} through this lap. We're backing "
                                   f"{name}'s championship.", f"Let {name} through, this lap."))
            elif s.priority == "team" and pace is not None and pace >= FASTER_S and (target or (laps_left or 0) > 3):
                why = (f" and can attack {target['name']} for P{target['position']}" if target else "")
                calls.append(_call("swap", "urgent", f"Team order: let {name} through this lap. {name} is "
                                   f"{pace:.1f} s a lap quicker{why}. Best for the team's points.",
                                   f"Let {name} through. {name} is quicker."))
            elif s.priority in ("team", "me") and pace is not None and abs(pace) < FASTER_S and me["position"] <= 10:
                quiet = (not ahead or (me.get("gap_ahead") or 99) > QUIET_S)
                below = by_pos.get(mate["position"] + 1)
                quiet &= not below or (below.get("gap_ahead") or 99) > QUIET_S
                if quiet:
                    calls.append(_call("hold", "advice", f"Hold position with {name}. No racing your teammate: "
                                       "bring both cars home in the points.", "Hold position. No racing your teammate."))
        if ahead is mate and (me.get("gap_ahead") or 99) < CLOSE_S and pace is not None and pace <= -FASTER_S:
            calls.append(_call("pass_mate", "advice", f"You're {-pace:.1f} s a lap quicker than {name}. Pass cleanly: "
                               "no risks with your teammate.", f"You're quicker than {name}. Pass cleanly."))
        if ahead is mate and behind and behind is not mate and gap_behind is not None and gap_behind < CLOSE_S \
                and s.priority in ("team", "teammate"):
            calls.append(_call("rear_gunner", "advice", f"{behind['name']} is {gap_behind:.1f} s behind. Defend: "
                               f"you're protecting {name}'s P{mate['position']}.", f"Defend. You're protecting {name}."))

    if title_rival and s.priority in ("me", "team") and title_rival is not me:
        if title_rival is behind and gap_behind is not None and gap_behind < CLOSE_S:
            calls.append(_call("rival_behind", "advice", f"{title_rival['name']}, your title rival, is "
                               f"{gap_behind:.1f} s behind. Defend, but no risks: finishing matters most.",
                               "Title rival behind. Defend, no risks."))
        elif title_rival is ahead and (me.get("gap_ahead") or 99) < CLOSE_S:
            swing = 2 * (race_points(ahead["position"], s.sprint) - race_points(me["position"], s.sprint))
            worth = f"Passing them is a {swing}-point swing in the title fight." if swing > 0 else "Every place counts."
            calls.append(_call("rival_ahead", "advice", f"Your title rival {title_rival['name']} is "
                               f"{me['gap_ahead']:.1f} s ahead. {worth}", "Title rival ahead. Every point counts."))
    return calls


def pit_calls(me: dict | None, mate: dict | None, behind: dict | None, window: dict | None,
              box_now: bool, lap: int | None, stay_cost: float | None, stack_cost: float = 4.0) -> list[dict]:
    """Pit-lane teamwork when a stop is coming: don't stack behind the teammate, and cover a
    rival's undercut. stay_cost: what one more lap before the stop costs (from the pit window
    curve; None if it isn't allowed)."""
    calls = []
    if box_now and mate and mate.get("in_pit") and not (me or {}).get("in_pit"):
        if stay_cost is not None and stay_cost < stack_cost:
            calls.append(_call("stack", "urgent", f"Stay out one more lap: {mate['name']} is in the pits and we'd "
                               f"stack, about {stack_cost:.0f} s waiting. One more lap costs only {stay_cost:.1f} s.",
                               f"Stay out. {mate['name']} is in the box. Box next lap."))
        else:
            calls.append(_call("stack", "advice", f"{mate['name']} is in the pits too. Box anyway: we'll stack, but "
                               "staying out costs more.", "Box anyway. We'll stack."))
    if behind and behind.get("in_pit") and (behind.get("gap_ahead") or 99) < ATTACK_S and window and lap:
        if window["earliest"] <= lap <= window["latest"] and not box_now:
            calls.append(_call("cover", "urgent", f"{behind['name']} is pitting behind you: box this lap to cover "
                               f"the undercut (our window is laps {window['earliest']}–{window['latest']}).",
                               "Box this lap to cover the undercut."))
        elif not box_now:
            calls.append(_call("cover", "advice", f"{behind['name']} has pitted from behind: push this lap to stay "
                               "ahead after their stop.", "Car behind pitted. Push now."))
    return calls
