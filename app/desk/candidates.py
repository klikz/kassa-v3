"""Candidate events of a kassa session, from the perception records: the cashier's and the customer's hands meeting
(a handshake or money passed: phase 4 tells which), and things put on the desk by one and taken by the other. Pure;
the desk process feeds it and keeps what it finds with the session. There is no hand-over zone: money may pass
anywhere over the desk, so who the hands belong to (the cashier's seat, the session's customer) decides."""

from __future__ import annotations

from dataclasses import dataclass

from app.desk.hands import closest_hands, hand_points, person_scale
from app.desk.session import is_staff, seated
from app.logic.deskwatch import DIR_MIN

# Two camera views of one meeting of hands start or end this close (s).
FUSE_S = 1.0
# Two boxes, one this much inside the other, are one body found twice or one person right in front of the other:
# their hands meet in the picture only (real handovers on 2026-10-23/24 covered at most 0.17).
SAME_BODY_COVER = 0.8
# A meeting of hands one camera alone saw is its angle's when the other camera, from a little before to a little after
# (VETO_PAD_S), saw the customer and someone else with their hands in VETO_MIN_FRAMES frames at least (half of its
# frames) and their nearest hands never came within VETO_RATIO of the smaller one's size (three times the contact).
# On 2026-10-23..26 such meetings were people side by side or one behind the other in the picture; a real handover
# seen by the customer camera alone (2026-10-24 10:15:42) came within 0.26 on the cashier camera. Both cameras are
# not required: the cashier camera missed that one.
VETO_PAD_S = 1.0
VETO_MIN_FRAMES = 5
VETO_RATIO = 1.0
OTHER_SIDE = {"cashier": "customer", "customer": "cashier"}


def _covered(a: list, b: list) -> float:
    """How much of the smaller of two boxes lies inside the other."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return width * height / smaller if smaller > 0 else 0.0


@dataclass
class Meet:
    side: str
    start: float
    end: float
    cashier_track: int
    customer_track: int
    hands: tuple[str, str]
    point: tuple[float, float]
    closest_ratio: float
    # Who gave: `cashier`, or `other` (someone at the desk who is not the cashier nor the session's customer; the
    # desk names them when it knows their face). `cashier_track` is the giver's track either way.
    giver_role: str = "cashier"


class _Episode:
    def __init__(
        self,
        tc: float,
        cashier: int,
        customer: int,
        hands: tuple[str, str],
        point,
        ratio: float,
        role: str,
    ) -> None:
        self.start = self.last = tc
        self.cashier, self.customer, self.hands, self.point, self.ratio = (
            cashier,
            customer,
            hands,
            point,
            ratio,
        )
        self.role = role


class MeetWatch:
    """Per camera side: a customer's hands and the cashier's closer than `contact_ratio` of the smaller person's size,
    for `meet_min_s` at least, breaks of up to `meet_gap_s` not counting. All of the cashier's meetings count, the
    waiting area's too. With `anyone` (off hours) someone who is not the cashier may be the giver as well, and then
    nobody in the waiting area counts. The session's customers meeting each other never count."""

    def __init__(self, config: dict) -> None:
        self.ratio = float(config.get("contact_ratio", 0.35))
        self.min_s = float(config.get("meet_min_s", 0.15))
        self.gap_s = float(config.get("meet_gap_s", 0.5))
        self.open: dict[str, _Episode] = {}
        # Per side: (tc, the nearest a customer's and anyone else's hands came in that frame, None when no two were seen).
        self.closest: dict[str, list[tuple[float, float | None]]] = {}

    def step(
        self,
        tc: float,
        side: str,
        record: dict,
        cashier_tracks: set[int],
        customer_tracks: set[int],
        anyone: bool = False,
    ) -> list[Meet]:
        people = {
            int(person["id"]): person
            for person in record.get("people") or []
            if person.get("id") is not None
            and not (anyone and (person.get("who") or {}).get("waiting"))
        }
        best = None
        nearest = None
        customers = (customer_tracks - cashier_tracks) & set(people)
        givers = set(people) - customers
        for giver in givers if anyone else givers & cashier_tracks:
            for customer in customers:
                if _covered(people[giver]["box"], people[customer]["box"]) >= SAME_BODY_COVER:
                    continue
                found = closest_hands(people[giver], people[customer])
                if found is None:
                    continue
                distance, mine, theirs, point = found
                ratio = distance / min(person_scale(people[giver]), person_scale(people[customer]))
                nearest = ratio if nearest is None else min(nearest, ratio)
                role = "cashier" if giver in cashier_tracks else "other"
                # The cashier first when both are as close: it is their desk.
                rank = (ratio, role != "cashier")
                if ratio <= self.ratio and (best is None or rank < best[0]):
                    best = (rank, giver, customer, (mine, theirs), point, role)
        history = self.closest.setdefault(side, [])
        history.append((tc, nearest))
        while history and history[0][0] < tc - 120.0:
            history.pop(0)
        episode = self.open.get(side)
        if best is not None:
            (ratio, _), giver, customer, hands, point, role = best
            if episode is None:
                self.open[side] = _Episode(tc, giver, customer, hands, point, ratio, role)
            else:
                episode.last = tc
                if role == "cashier" and episode.role != "cashier":
                    episode.role, episode.cashier = role, giver
                if ratio < episode.ratio:
                    episode.ratio, episode.hands, episode.point = ratio, hands, point
            return []
        if episode is not None and tc - episode.last > self.gap_s:
            return self._end(side)
        return []

    def _end(self, side: str) -> list[Meet]:
        episode = self.open.pop(side)
        if episode.last - episode.start < self.min_s:
            return []
        return [
            Meet(
                side,
                episode.start,
                episode.last,
                episode.cashier,
                episode.customer,
                episode.hands,
                episode.point,
                episode.ratio,
                episode.role,
            )
        ]

    def angle_only(self, meet: Meet) -> bool:
        """The other camera saw the two apart all along: the meeting is the angle of `meet.side`'s camera."""
        rows = [
            ratio
            for at, ratio in self.closest.get(OTHER_SIDE[meet.side], [])
            if meet.start - VETO_PAD_S <= at <= meet.end + VETO_PAD_S
        ]
        seen = [ratio for ratio in rows if ratio is not None]
        return (
            len(seen) >= VETO_MIN_FRAMES and len(seen) >= 0.5 * len(rows) and min(seen) > VETO_RATIO
        )

    def flush(self, tc: float) -> list[Meet]:
        """The meetings still going when the session ends."""
        found = []
        for side in list(self.open):
            found += self._end(side)
        return found


def fuse_meets(meets: list[Meet]) -> list[dict]:
    """One candidate per meeting of hands: the two cameras' views of it joined when they start or end within
    FUSE_S of each other."""
    candidates: list[dict] = []
    for meet in sorted(meets, key=lambda item: item.start):
        view = {
            "hands": list(meet.hands),
            "ratio": round(meet.closest_ratio, 3),
            "point": [round(meet.point[0]), round(meet.point[1])],
            "giver": meet.cashier_track,
            "taker": meet.customer_track,
            "giver_role": meet.giver_role,
        }
        joined = next(
            (
                item
                for item in candidates
                if meet.side not in item["views"]
                and meet.start <= item["end"] + FUSE_S
                and meet.end >= item["start"] - FUSE_S
            ),
            None,
        )
        if joined is not None:
            joined["start"] = min(joined["start"], meet.start)
            joined["end"] = max(joined["end"], meet.end)
            joined["views"] = sorted(joined["views"] + [meet.side])
            joined["features"][meet.side] = view
            if meet.giver_role == "cashier":
                joined["from_role"] = "cashier"
            continue
        candidates.append(
            {
                "kind": "hands_meet",
                "start": meet.start,
                "end": meet.end,
                "from_role": meet.giver_role,
                "to_role": "customer",
                "views": [meet.side],
                "features": {meet.side: view},
            }
        )
    return candidates


# A change of a desk cell stands this long (s), uncovered, before it is a thing put there (or gone, taken).
SETTLE_S = 1.0
# Whose doing a change is: the last hand over the cell at most this long (s) before it; none, nobody's (a sleeve,
# a shadow, a screen).
HAND_BEFORE_S = 3.0
# Hands over a cell are remembered this long (s): long enough to name who took, once the cell settled back.
HAND_KEEP_S = SETTLE_S + HAND_BEFORE_S + 1.0


class DeskPasses:
    """Things put on the desk and taken off it, per camera side, from the desk cells in the perception records and
    the hands over them: `desk_put` by whose hand was last over the cells before they changed, `desk_take` by whose
    hand was last over them before they went back, and `desk_pass` when one role put and the other took."""

    def __init__(self) -> None:
        self.sides: dict[str, dict] = {}
        self.next_group = 0

    def _side(self, side: str) -> dict:
        return self.sides.setdefault(side, {"box": None, "grid": None, "hands": {}, "cells": {}})

    def _cells_near(self, state: dict, x: float, y: float) -> list[int]:
        x1, y1, x2, y2 = state["box"]
        rows, cols = state["grid"]
        col = int((x - x1) / max(1e-6, (x2 - x1) / cols))
        row = int((y - y1) / max(1e-6, (y2 - y1) / rows))
        return [
            r * cols + c
            for r in range(row - 1, row + 2)
            for c in range(col - 1, col + 2)
            if 0 <= r < rows and 0 <= c < cols
        ]

    def _who(
        self, state: dict, cells, before: float, roles: dict[int, str]
    ) -> tuple[int, str] | None:
        best = None
        for cell in cells:
            for at, track in state["hands"].get(cell, []):
                if (
                    before - HAND_BEFORE_S <= at <= before
                    and track in roles
                    and (best is None or at > best[0])
                ):
                    best = (at, track)
        return None if best is None else (best[1], roles[best[1]])

    def step(self, tc: float, side: str, record: dict, roles: dict[int, str]) -> list[dict]:
        """`roles`: the role (`cashier` | `customer`) of the tracks of this side that count now."""
        state = self._side(side)
        desk = record.get("desk")
        if desk:
            state["box"], state["grid"] = desk["box"], desk["grid"]
        if state["box"] is None:
            return []
        for person in record.get("people") or []:
            track = person.get("id")
            if track is None or int(track) not in roles:
                continue
            for _, x, y in hand_points(person):
                for cell in self._cells_near(state, x, y):
                    history = state["hands"].setdefault(cell, [])
                    if not history or history[-1] != (tc, int(track)):
                        history.append((tc, int(track)))
                    while history and history[0][0] < tc - HAND_KEEP_S:
                        history.pop(0)
        if not desk:
            return []
        if desk.get("reset"):
            # The desk was learnt anew (its light changed): what was seen on it is not known to be gone.
            state["cells"] = {}
            return []
        changed, covered = set(desk.get("changed") or []), set(desk.get("covered") or [])
        directions = dict(zip(desk.get("changed") or [], desk.get("dir") or [], strict=False))
        cells = state["cells"]
        for cell in changed:
            info = cells.setdefault(cell, {"state": "new", "since": tc, "gone": None})
            info["gone"] = None
            info["dir"] = float(directions.get(cell, 0.0))
        for cell, info in cells.items():
            if cell not in changed and cell not in covered and info["gone"] is None:
                info["gone"] = tc
        events: list[dict] = []
        settled = [
            cell
            for cell, info in cells.items()
            if info["state"] == "new"
            and info["gone"] is None
            and cell not in covered
            and tc - info["since"] >= SETTLE_S
        ]
        puts: dict[tuple[int, str], list[int]] = {}
        for cell in settled:
            actor = self._who(state, [cell], cells[cell]["since"], roles)
            if actor is None:
                cells[cell]["state"] = "nobody"
                continue
            puts.setdefault(actor, []).append(cell)
        for (track, role), group in puts.items():
            self.next_group += 1
            start = min(cells[cell]["since"] for cell in group)
            direction = sum(cells[cell].get("dir", 0.0) for cell in group) / len(group)
            if direction <= -DIR_MIN:
                # There is less on the desk than it had when learnt: a thing that stood there was taken.
                for cell in group:
                    cells[cell].update(
                        state="taken", track=track, role=role, group=self.next_group, put_at=start
                    )
                features = {
                    "cells": len(group),
                    "track": track,
                    "dir": round(direction, 2),
                    "stood": True,
                }
                events.append(
                    {
                        "kind": "desk_take",
                        "start": start,
                        "end": tc,
                        "from_role": None,
                        "to_role": role,
                        "views": [side],
                        "features": {side: features},
                        "live_cells": sorted(group),
                    }
                )
                continue
            for cell in group:
                cells[cell].update(
                    state="put", track=track, role=role, group=self.next_group, put_at=start
                )
            events.append(
                {
                    "kind": "desk_put",
                    "start": start,
                    "end": tc,
                    "from_role": role,
                    "to_role": None,
                    "views": [side],
                    "features": {
                        side: {"cells": len(group), "track": track, "dir": round(direction, 2)}
                    },
                    "live_cells": sorted(group),
                }
            )
        gone = [
            cell
            for cell, info in cells.items()
            if info["gone"] is not None and tc - info["gone"] >= SETTLE_S
        ]
        takes: dict[tuple, list[int]] = {}
        for cell in gone:
            info = cells.pop(cell)
            if info["state"] != "put":
                continue  # nobody's, or a thing taken and brought back
            actor = self._who(state, [cell], info["gone"], roles)
            takes.setdefault((actor, info["group"], info["role"], info["put_at"]), []).append(cell)
        for (actor, _, put_role, put_at), group in takes.items():
            if actor is None:
                continue
            track, role = actor
            events.append(
                {
                    "kind": "desk_take",
                    "start": tc - SETTLE_S,
                    "end": tc,
                    "from_role": None,
                    "to_role": role,
                    "views": [side],
                    "features": {side: {"cells": len(group), "track": track}},
                    "live_cells": sorted(group),
                }
            )
            if role != put_role:
                events.append(
                    {
                        "kind": "desk_pass",
                        "start": put_at,
                        "end": tc,
                        "from_role": put_role,
                        "to_role": role,
                        "views": [side],
                        "features": {side: {"cells": len(group), "track": track}},
                        "live_cells": sorted(group),
                    }
                )
        return events


def join_views(events: list[dict]) -> list[dict]:
    """Desk events of both cameras as one: the same kind with the same roles, starting or ending within FUSE_S."""
    joined: list[dict] = []
    for event in sorted(events, key=lambda item: item["start"]):
        side = event["views"][0]
        match = next(
            (
                item
                for item in joined
                if item["kind"] == event["kind"]
                and (item["from_role"], item["to_role"]) == (event["from_role"], event["to_role"])
                and side not in item["views"]
                and event["start"] <= item["end"] + FUSE_S
                and event["end"] >= item["start"] - FUSE_S
            ),
            None,
        )
        if match is None:
            joined.append(
                {**event, "views": list(event["views"]), "features": dict(event["features"])}
            )
            continue
        match["start"] = min(match["start"], event["start"])
        match["end"] = max(match["end"], event["end"])
        match["views"] = sorted(match["views"] + [side])
        match["features"].update(event["features"])
    return joined


# A desk event of one camera counts once the other camera saw the same kind on its desk (put; take or pass) starting
# or ending within FUSE_S: one camera alone is fooled by its angle (on 2026-10-26 a customer's hand over the desk in
# the cashier camera's picture stood a metre from it in the customer camera's, 130 of 198 customer puts). Each camera
# names whose hand it sees; when the two name different roles, the customer camera's goes for both (it sees how far
# the customer stands from the desk; the cashier camera, behind the desk, takes a customer a metre off for one at it).
# Unconfirmed, an event waits this long (s) for the other.
CONFIRM_WAIT_S = 5.0
# The customer camera's customer standing farther than this (m, from the desk's edge, `who.edge`) has no hand on the
# desk: a take or put named theirs is not kept. Overridden by `customer_reach_m` of the desk settings.
REACH_M = 0.8
# How far back (s) where each track stood is remembered: a put is found once its cells settled, a while after the hand.
EDGE_KEEP_S = 2 * HAND_KEEP_S


def _span(event: dict) -> tuple[float, float]:
    """When a desk event happened: a pass at its take."""
    return (
        (event["end"] - SETTLE_S, event["end"])
        if event["kind"] == "desk_pass"
        else (event["start"], event["end"])
    )


def _family(kind: str) -> str:
    return "put" if kind == "desk_put" else "take"


def _role(event: dict) -> str | None:
    return event["from_role"] if event["kind"] == "desk_put" else event["to_role"]


def _set_role(event: dict, role: str | None) -> None:
    if event["kind"] == "desk_put":
        event["from_role"] = role
    else:
        event["to_role"] = role


# A track seen this many frames, mostly in the cashier's seat, stays the cashier while it leans out of it (handing
# money over the desk moves the box).
SEAT_MIN_FRAMES = 10
SEAT_SHARE = 0.5


# A hand over the desk and back within this long (s) of a meeting of that person's hands is the meeting itself.
CROSS_PAD_S = 1.0
# A crossing is over once the hand has been back this long (s); one held longer is reported anyway.
CROSS_GAP_S = 0.5
CROSS_HOLD_S = 3.0


class CrossWatch:
    """A customer's hand past the middle of the desk, over the cashier's half (`cross_ratio` of it at least), for
    `cross_min_s`. `geometry` (per side, shares of the picture): how deep past the middle and which part of the
    cashier's half a point reaches; no geometry, no crossings on that side."""

    def __init__(self, config: dict) -> None:
        self.geometry = config.get("geometry") or {}
        self.margin = float(config.get("cross_margin", 0.04))
        self.ratio = float(config.get("cross_ratio", 0.5))
        self.min_s = float(config.get("cross_min_s", 0.4))
        self.open: dict[tuple[str, int], list[float]] = {}
        self.said: set[tuple[str, int]] = set()

    def step(
        self, tc: float, side: str, record: dict, cashiers: set[int], customers: set[int]
    ) -> list[dict]:
        shape = self.geometry.get(side)
        width, height = (record.get("wh") or [0, 0])[:2]
        if shape is None or not width or not height:
            return []
        here: dict[int, float] = {}
        for person in record.get("people") or []:
            track = person.get("id")
            if track is None or int(track) not in customers or int(track) in cashiers:
                continue
            for _, x, y in hand_points(person):
                point = (x / width, y / height)
                depth = shape.cashier_depth(point) if shape.on_desk(point) else 0.0
                if depth > self.margin and shape.cashier_share(point) >= self.ratio:
                    here[int(track)] = max(here.get(int(track), 0.0), depth)
        found = []
        for track, depth in here.items():
            key = (side, track)
            span = self.open.setdefault(key, [tc, tc, depth])
            span[1], span[2] = tc, max(span[2], depth)
            if key not in self.said and tc - span[0] >= CROSS_HOLD_S:
                found += self._event(key, span)
                self.said.add(key)
        for key in [
            key for key, span in self.open.items() if key[0] == side and tc - span[1] > CROSS_GAP_S
        ]:
            span = self.open.pop(key)
            if key in self.said:
                self.said.discard(key)
            else:
                found += self._event(key, span)
        return found

    def _event(self, key: tuple[str, int], span: list[float]) -> list[dict]:
        side, track = key
        if span[1] - span[0] < self.min_s:
            return []
        return [
            {
                "kind": "desk_cross",
                "start": span[0],
                "end": span[1],
                "from_role": "customer",
                "to_role": "cashier",
                "views": [side],
                "features": {side: {"track": track, "depth": round(span[2], 3)}},
            }
        ]

    def flush(self) -> list[dict]:
        found = [
            event
            for key, span in self.open.items()
            if key not in self.said
            for event in self._event(key, span)
        ]
        self.open, self.said = {}, set()
        return found


class CandidateWatch:
    """One open session's candidates, from both cameras' records: the cashier (in each camera's cashier seat, or
    mostly there so far, or known by face) and the session's customers there. The desk process and the replay both
    go through it."""

    def __init__(self, config: dict) -> None:
        self.config = config
        self.reach_m = float(config.get("customer_reach_m", REACH_M))
        # What was found since the desk page was last told (`live_cells`: which desk cells), drained by the desk.
        self.fresh: list[dict] = []
        self.reset()

    def reset(self) -> None:
        self.meets = MeetWatch(self.config)
        self.passes = DeskPasses()
        self.found_meets: list[Meet] = []
        # Meetings waiting VETO_PAD_S past their end for the other camera's look.
        self.meets_waiting: list[Meet] = []
        self.found_desk: list[dict] = []
        self.cross = CrossWatch(self.config)
        self.found_cross: list[dict] = []
        # Each camera's desk events of the last CONFIRM_WAIT_S, waiting for (or confirmed by) the other camera's.
        self.desk_waiting: list[dict] = []
        # (side, track) -> [frames seen, frames in the cashier's seat]
        self.seated: dict[tuple[str, int], list[int]] = {}
        # (side, track) -> [(tc, metres from the desk's edge)] of the last EDGE_KEEP_S
        self.edges: dict[tuple[str, int], list[tuple[float, float]]] = {}

    def _cashiers(
        self, side: str, people: list[dict], seat, height: float, known: set[int]
    ) -> set[int]:
        found = set()
        for person in people:
            track = int(person["id"])
            count = self.seated.setdefault((side, track), [0, 0])
            count[0] += 1
            here = seated(person, seat, height, self.config.get("till"))
            count[1] += int(here)
            if (
                here
                or track in known
                or is_staff(person)
                or (count[0] >= SEAT_MIN_FRAMES and count[1] >= SEAT_SHARE * count[0])
            ):
                found.add(track)
        return found

    def step(
        self,
        tc: float,
        side: str,
        record: dict,
        seat,
        customer_tracks: set[int],
        known_cashiers: set[int] = frozenset(),
        anyone: bool = False,
    ) -> None:
        """`known_cashiers`: this side's tracks whose face is on the desk's cashier list. `anyone`: meetings of the
        customers with someone who is not the cashier count too (`MeetWatch`)."""
        people = [person for person in record.get("people") or [] if person.get("id") is not None]
        height = float((record.get("wh") or [0, 0])[1])
        cashier = self._cashiers(side, people, seat, height, set(known_cashiers))
        self._keep_edges(tc, side, people)
        customers = set(customer_tracks) - cashier
        self.meets_waiting += self.meets.step(tc, side, record, cashier, customers, anyone)
        self._judge_meets(tc)
        roles = {track: "cashier" for track in cashier} | {track: "customer" for track in customers}
        self.desk_waiting = [
            item for item in self.desk_waiting if tc - item["seen"] <= CONFIRM_WAIT_S
        ]
        for event in self.passes.step(tc, side, record, roles):
            self._confirm(tc, side, event)
        self.found_cross += self.cross.step(tc, side, record, cashier, customers)

    def _keep_edges(self, tc: float, side: str, people: list[dict]) -> None:
        for person in people:
            edge = (person.get("who") or {}).get("edge")
            if edge is not None:
                self.edges.setdefault((side, int(person["id"])), []).append((tc, float(edge)))
        for key in [key for key in self.edges if key[0] == side]:
            kept = [item for item in self.edges[key] if item[0] >= tc - EDGE_KEEP_S]
            if kept:
                self.edges[key] = kept
            else:
                del self.edges[key]

    def _edge(self, side: str, track, start: float, end: float) -> float | None:
        """How near (m) the track came to the desk's edge from `start` to `end`; None, not known."""
        if track is None:
            return None
        seen = [
            edge
            for at, edge in self.edges.get((side, int(track)), [])
            if start - HAND_BEFORE_S <= at <= end
        ]
        return min(seen) if seen else None

    def _out_of_reach(self, side: str, event: dict) -> bool:
        """The customer camera's customer named for a desk event stood too far from the desk to reach it."""
        if side != "customer" or _role(event) != "customer":
            return False
        features = event["features"][side]
        edge = self._edge(side, features.get("track"), *_span(event))
        if edge is None:
            return False
        features["edge"] = round(edge, 2)
        return edge > self.reach_m

    def _judge_meets(self, tc: float | None) -> None:
        """Meetings whose other camera's look is in (all of them when `tc` is None): kept unless the angle's."""
        ready = [meet for meet in self.meets_waiting if tc is None or tc - meet.end > VETO_PAD_S]
        self.meets_waiting = [meet for meet in self.meets_waiting if meet not in ready]
        for meet in ready:
            if self.meets.angle_only(meet):
                continue
            self.found_meets.append(meet)
            self.fresh.append(
                {
                    "kind": "hands_meet",
                    "side": meet.side,
                    "start": meet.start,
                    "end": meet.end,
                    "from_role": meet.giver_role,
                    "to_role": "customer",
                    "point": list(meet.point),
                }
            )

    def _confirm(self, tc: float, side: str, event: dict) -> None:
        """Keep `event` and the other camera's like it once both cameras saw it; the customer camera names whose."""
        if self._out_of_reach(side, event):
            # Not the customer's: the hand over the cells was someone else's in the picture only.
            _set_role(event, None)
        item = {
            "event": event,
            "side": side,
            "cells": event.pop("live_cells", []),
            "seen": tc,
            "kept": False,
        }
        start, end = _span(event)
        self._agree(item)
        for other in self.desk_waiting:
            if other["side"] == side or _family(other["event"]["kind"]) != _family(event["kind"]):
                continue
            other_start, other_end = _span(other["event"])
            if start <= other_end + FUSE_S and end >= other_start - FUSE_S:
                mine, theirs = (item, other) if side == "customer" else (other, item)
                role = _role(mine["event"])
                if role is None:
                    # The customer camera saw the change, nobody in reach: the other camera's role, unless customer.
                    role = _role(theirs["event"])
                    role = None if role == "customer" else role
                    _set_role(mine["event"], role)
                if role is None:
                    continue
                if _role(theirs["event"]) != role:
                    _set_role(theirs["event"], role)
                for found in (other, item):
                    if not found["kept"]:
                        found["kept"] = True
                        self.found_desk.append(found["event"])
                        self.fresh.append(
                            {**found["event"], "side": found["side"], "cells": found["cells"]}
                        )
        self.desk_waiting.append(item)

    def _agree(self, item: dict) -> None:
        """One change of the desk that one camera took for a thing put and the other for a thing taken: what the
        surer camera saw (by how much the cells changed) goes for both."""
        event, side = item["event"], item["side"]
        mine = event["features"][side].get("dir")
        if mine is None:
            return
        start, end = _span(event)
        for other in self.desk_waiting:
            seen, where = other["event"], other["side"]
            theirs = (seen.get("features") or {}).get(where, {}).get("dir")
            if (
                where == side
                or other["kept"]
                or theirs is None
                or _family(seen["kind"]) == _family(event["kind"])
            ):
                continue
            begun, done = _span(seen)
            if start > done + FUSE_S or end < begun - FUSE_S:
                continue
            weight = (
                abs(mine) * event["features"][side]["cells"]
                - abs(theirs) * seen["features"][where]["cells"]
            )
            winner, loser = (event, seen) if weight >= 0 else (seen, event)
            role = loser["from_role"] or loser["to_role"]
            loser["kind"] = winner["kind"]
            put = winner["kind"] == "desk_put"
            loser["from_role"], loser["to_role"] = (role, None) if put else (None, role)
            return

    def meeting_now(self) -> dict[str, tuple[float, float]]:
        """Where each side sees the cashier's and a customer's hands meeting right now."""
        return {side: episode.point for side, episode in self.meets.open.items()}

    def drain(self) -> list[dict]:
        found, self.fresh = self.fresh, []
        return found

    def take(self, tc: float) -> list[dict]:
        self.meets_waiting += self.meets.flush(tc)
        self._judge_meets(None)
        crossings = [
            item
            for item in self.found_cross + self.cross.flush()
            if not any(
                meet.side == item["views"][0]
                and meet.customer_track == item["features"][meet.side]["track"]
                and meet.start - CROSS_PAD_S <= item["end"]
                and item["start"] <= meet.end + CROSS_PAD_S
                for meet in self.found_meets
            )
        ]
        found = fuse_meets(self.found_meets) + join_views(self.found_desk) + join_views(crossings)
        self.reset()
        return sorted(found, key=lambda item: item["start"])


def shown(kind: str, to_role: str | None, views: list | None = None) -> bool:
    """Whether a session's moment is shown (the page's list, the live picture, the Telegram message): meetings of
    hands, and things the customer took off the desk. Things put on it and the cashier's takes are kept with the
    session all the same (the page shows them on asking)."""
    if kind in ("desk_take", "desk_pass"):
        return to_role == "customer"
    if kind == "desk_cross":
        return len(views or []) > 1
    return kind != "desk_put"


# The same moment repeated back to back (the next starting within this long, s, of the last one's end) is shown once:
# a take is found once per thing put and per camera, so one handful taken came out as thirty takes (2026-10-26 11:41).
GROUP_GAP_S = 2.0


def group_repeats(moments: list[dict], gap_s: float = GROUP_GAP_S) -> list[list[dict]]:
    """`moments` (`kind`, `from_role`, `to_role`, `start`, `end` in s): the same kind with the same roles repeated
    back to back as one group, oldest first. A moment the user marked missed stays alone."""
    groups: list[dict] = []
    last: dict[tuple, dict] = {}
    for moment in sorted(moments, key=lambda item: item["start"]):
        key = (moment["kind"], moment.get("from_role"), moment.get("to_role"))
        end = moment.get("end") if moment.get("end") is not None else moment["start"]
        group = last.get(key)
        if (
            group is not None
            and moment["kind"] != "missed"
            and moment["start"] <= group["end"] + gap_s
        ):
            group["members"].append(moment)
            group["end"] = max(group["end"], end)
            continue
        last[key] = {"end": end, "members": [moment]}
        groups.append(last[key])
    return [group["members"] for group in groups]


def candidate_recall(events: list[dict]) -> dict:
    """From the user's labels: candidates that were something (money, a handshake, something else) are found, the
    `missed` ones the user added are not; `nothing` labels count the candidates that were nothing."""
    found = sum(
        1
        for item in events
        if item["kind"] != "missed" and item.get("label") in ("money", "handshake", "other")
    )
    missed = sum(1 for item in events if item["kind"] == "missed")
    false = sum(1 for item in events if item["kind"] != "missed" and item.get("label") == "nothing")
    unlabelled = sum(1 for item in events if item["kind"] != "missed" and not item.get("label"))
    total = found + missed
    return {
        "found": found,
        "missed": missed,
        "recall": found / total if total else 0.0,
        "false": false,
        "unlabelled": unlabelled,
    }
