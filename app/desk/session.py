"""Customer sessions of a kassa desk from who stands where, frame by frame. Pure: no database, no camera."""

from __future__ import annotations

from dataclasses import dataclass, field

from shapely.geometry import Point

# Ankle points (COCO 15, 16; the same indexes among the kassa's 65 kept points) this sure say where someone stands.
FEET = (15, 16)
FEET_SCORE = 0.3
# Ankles further below the person's box than this share of its height are guessed, not seen.
FEET_OUTSIDE = 0.03


def foot_point(person: dict) -> tuple[float, float]:
    """Where a person stands: between the ankles when both are seen (inside the box), else the middle of the box's bottom edge (at a
    desk the legs are often hidden: the box then ends where the desk hides them)."""
    points = person.get("kp")
    if points is None:
        points = []
    x1, y1, x2, y2 = person["box"]
    # Ankles below the box are the model's guess at legs a desk hides, not where one stands.
    below = y2 + FEET_OUTSIDE * (y2 - y1)
    feet = [
        points[index]
        for index in FEET
        if index < len(points) and points[index][2] >= FEET_SCORE and points[index][1] <= below
    ]
    if len(feet) == len(FEET):
        return sum(point[0] for point in feet) / len(feet), sum(point[1] for point in feet) / len(
            feet
        )
    return (x1 + x2) / 2, y2


def in_zone(person: dict, zone) -> bool:
    if zone is None:
        return False
    return zone.contains(Point(*foot_point(person)))


# The cashier's seat reaches this share of the picture's height past its drawn edge: a seated cashier's box ends where
# the desk hides them, or at the picture's edge, a little outside the seat as drawn, and leaning over the desk moves it.
SEAT_MARGIN = 0.04
_seats: dict[int, tuple[object, float, object]] = {}


def in_seat(person: dict, seat, height: float) -> bool:
    """Whether someone sits in the cashier's seat: their foot point (kept inside the picture) within the seat grown by
    SEAT_MARGIN of the picture's height."""
    if seat is None:
        return False
    margin = SEAT_MARGIN * float(height or 0.0)
    kept = _seats.get(id(seat))
    if kept is None or kept[0] is not seat or kept[1] != margin:
        if len(_seats) > 64:
            _seats.clear()
        kept = _seats[id(seat)] = (seat, margin, seat.buffer(margin) if margin > 0 else seat)
    x, y = foot_point(person)
    if height:
        y = min(y, float(height) - 1.0)
    return kept[2].contains(Point(x, y))


# While a customer is being confirmed, a moment unseen (a missed detection) this long does not start them over (s).
PENDING_GAP_S = 1.0


def desk_place(person: dict, till: int | None) -> str | None | bool:
    """Where the floor plan puts someone: `customer` or `cashier` side of this till's desk, None elsewhere; False when
    the floor plan does not know (no calibration, not yet a steady track)."""
    who = person.get("who") or {}
    if not who.get("floored"):
        return False
    if who.get("side") is None or (till is not None and who.get("till") not in (None, till)):
        return None
    return who["side"]


def is_staff(person: dict) -> bool:
    return bool((person.get("who") or {}).get("staff"))


def seated(person: dict, seat, height: float, till: int | None = None) -> bool:
    """In the cashier's seat: by the floor plan when it knows, else by the seat drawn in the picture."""
    place = desk_place(person, till)
    if place is False:
        return in_seat(person, seat, height)
    return place == "cashier"


def at_desk(person: dict, zone, till: int | None, near_m: float, min_px: float = 0.0) -> bool:
    """Standing at the desk as a customer: by the floor plan when it knows, else by the zone drawn in the picture."""
    place = desk_place(person, till)
    if place is False:
        return person["box"][3] - person["box"][1] >= min_px and in_zone(person, zone)
    return place == "customer" and float((person.get("who") or {}).get("edge") or 0.0) <= near_m


def presence(
    record: dict,
    zone,
    staff_tracks: set[int],
    min_height: float = 0.0,
    till: int | None = None,
    near_m: float = 1.2,
) -> set[int]:
    """The tracks of one camera's frame standing in its customer zone: not the desk's staff, and (for the customer
    camera, where the waiting sofa is further off) at least `min_height` of the picture tall."""
    height = float((record.get("wh") or [1, 1])[1]) or 1.0
    found = set()
    for person in record.get("people") or []:
        track = person.get("id")
        if track is None or int(track) in staff_tracks or is_staff(person):
            continue
        if (person.get("who") or {}).get("waiting"):
            continue
        if at_desk(person, zone, till, near_m, min_height * height):
            found.add(int(track))
    return found


@dataclass
class SessionEvent:
    kind: str  # open, close, reopen, finalize, discard
    at: float
    start: float
    end: float | None
    tracks: dict[str, set[int]] = field(default_factory=dict)


class SessionMachine:
    """One desk's customer sessions. The cashier camera's customer zone opens one (someone there `customer_min_s`)
    and brings it back; the customer camera's strip only keeps an open one going. Nobody on either for `leave_s`
    closes it; nobody back within `return_s` finalizes it, or discards it when it lasted under `min_session_s`.
    Several people at the desk together are one session."""

    def __init__(
        self,
        customer_min_s: float = 3.0,
        leave_s: float = 20.0,
        return_s: float = 120.0,
        min_session_s: float = 8.0,
    ) -> None:
        self.customer_min_s = customer_min_s
        self.leave_s = leave_s
        self.return_s = return_s
        self.min_session_s = min_session_s
        self.state = "idle"
        self.pending_since: float | None = None
        self.pending_seen: float | None = None
        self.start: float | None = None
        self.last_seen: float | None = None
        self.end: float | None = None
        self.tracks: dict[str, set[int]] = {"cashier": set(), "customer": set()}
        self.prev_tc: float | None = None
        # Something happened (hands met): not dropped however short.
        self.keep = False

    @classmethod
    def from_config(cls, config: dict) -> SessionMachine:
        return cls(
            float(config.get("customer_min_s", 3.0)),
            float(config.get("leave_s", 20.0)),
            float(config.get("return_s", 120.0)),
            float(config.get("min_session_s", 8.0)),
        )

    def restore(self, start: float, last_seen: float, end: float | None = None) -> None:
        """Carry on a session the desk had before it restarted: open, or closing since `end`."""
        self.state = "closing" if end is not None else "open"
        self.start, self.last_seen, self.end = start, last_seen, end
        self.prev_tc = last_seen

    def force_open(
        self, tc: float, start: float, customers: dict[str, set[int]]
    ) -> list[SessionEvent]:
        """Hands met before the customer had stood there long enough: the session opens at once and is kept."""
        self.keep = True
        if self.state != "idle":
            return []
        begun = start if self.pending_since is None else min(start, self.pending_since)
        self.state, self.start, self.last_seen, self.end = "open", begun, tc, None
        self.tracks = {side: set(customers.get(side) or ()) for side in ("cashier", "customer")}
        self.pending_since = self.pending_seen = None
        self.prev_tc = tc
        return [self._event("open", tc)]

    def _event(self, kind: str, at: float) -> SessionEvent:
        return SessionEvent(
            kind,
            at,
            self.start,
            self.end,
            {side: set(tracks) for side, tracks in self.tracks.items()},
        )

    def step(
        self,
        tc: float,
        customers: dict[str, set[int]],
        allowed: bool = True,
        opens: bool | None = None,
    ) -> list[SessionEvent]:
        """`customers`: per camera side, the tracks standing in its customer zone now. `allowed`: a new session may
        open (work hours, or the desk's own people at work). A gap in the records longer than `leave_s` (the desk's
        logs stopped: a restart) counts as everyone gone at its start, so the next person is not the same visit."""
        events: list[SessionEvent] = []
        previous, self.prev_tc = self.prev_tc, tc
        if previous is not None and tc - previous > self.leave_s and self.state != "idle":
            if self.state == "open":
                events += self._step(max(previous, self.last_seen) + self.leave_s, {}, allowed)
            if self.state == "closing" and tc - self.end >= self.return_s:
                events += self._step(self.end + self.return_s, {}, allowed)
        return events + self._step(tc, customers, allowed, opens)

    def _step(
        self, tc: float, customers: dict[str, set[int]], allowed: bool, opens: bool | None = None
    ) -> list[SessionEvent]:
        at_desk = customers.get("cashier") or set()
        kept = customers.get("customer") or set()
        opens = bool(at_desk) if opens is None else opens
        events: list[SessionEvent] = []
        if self.state == "idle":
            if opens and allowed:
                if self.pending_since is None or tc - (self.pending_seen or tc) > PENDING_GAP_S:
                    self.pending_since = tc
                self.pending_seen = tc
                if tc - self.pending_since >= self.customer_min_s:
                    self.state, self.start, self.last_seen, self.end = (
                        "open",
                        self.pending_since,
                        tc,
                        None,
                    )
                    self.tracks = {"cashier": set(at_desk), "customer": set(kept)}
                    self.pending_since = self.pending_seen = None
                    events.append(self._event("open", tc))
            return events
        if self.state == "open":
            if at_desk or kept:
                self.last_seen = tc
                self.tracks["cashier"] |= at_desk
                self.tracks["customer"] |= kept
            elif tc - self.last_seen >= self.leave_s:
                self.state, self.end = "closing", self.last_seen
                events.append(self._event("close", tc))
            return events
        # closing
        if opens:
            self.state, self.end, self.last_seen = "open", None, tc
            self.tracks["cashier"] |= at_desk
            self.tracks["customer"] |= kept
            events.append(self._event("reopen", tc))
        elif tc - self.end >= self.return_s:
            kind = (
                "finalize"
                if self.keep or self.end - self.start >= self.min_session_s
                else "discard"
            )
            events.append(self._event(kind, tc))
            self.state, self.start, self.last_seen, self.end = "idle", None, None, None
            self.keep = False
            self.tracks = {"cashier": set(), "customer": set()}
        return events


# A side's latest frame says who stands there for this long (s); after that the side counts as seeing nobody.
FRESH_S = 0.6


class DeskPresence:
    """Who stands in each camera's customer zone, frame by frame from both cameras' records: the cashier camera's
    feet in its zone, the customer camera's strip (with people far off left out by `customer_min_height`)."""

    def __init__(self, config: dict) -> None:
        self.config = config
        self.sizes: dict[str, tuple[int, int]] = {}
        self.zones: dict[str, object] = {}
        self.latest: dict[str, tuple[float, set[int]]] = {}
        self.floored: tuple[float, set[int]] = (-1e9, set())
        # Someone stands where a session may be opened from.
        self.opens = False

    def _zone(self, side: str):
        return self.zone(side, "customer")

    def zone(self, side: str, name: str):
        """One of a camera's zones in its pixels, once its picture size is known."""
        if (side, name) not in self.zones and side in self.sizes:
            from app.desk.config import zone_polygons

            polygons = zone_polygons(self.config, side, *self.sizes[side])
            for key in ("customer", "cashier", "desk"):
                self.zones[(side, key)] = polygons.get(key)
        return self.zones.get((side, name))

    def observe(
        self, tc: float, side: str, record: dict, staff_tracks: set[int] = frozenset()
    ) -> dict[str, set[int]]:
        if record.get("wh"):
            size = (int(record["wh"][0]), int(record["wh"][1]))
            if self.sizes.get(side) != size:
                self.sizes[side] = size
                self.zones = {key: value for key, value in self.zones.items() if key[0] != side}
        min_height = (
            float(self.config.get("customer_min_height", 0.35)) if side == "customer" else 0.0
        )
        till, near = self.config.get("till"), float(self.config.get("customer_near_m", 1.2))
        self.latest[side] = (
            tc,
            presence(record, self._zone(side), set(staff_tracks), min_height, till, near),
        )
        # The floor plan sees both cameras' people in one place: someone it puts at the desk may open a session from
        # the customer camera too (by its drawn zone alone that camera only keeps one going).
        if side == "customer":
            floored = {
                int(person["id"])
                for person in record.get("people") or []
                if person.get("id") is not None and desk_place(person, till) == "customer"
            }
            self.floored = (tc, self.latest[side][1] & floored)
        out = {
            name: (found if tc - seen <= FRESH_S else set())
            for name, (seen, found) in self.latest.items()
        }
        at, found = self.floored
        self.opens = bool(out.get("cashier")) or (tc - at <= FRESH_S and bool(found))
        return out


def replay(records, config: dict) -> list[SessionEvent]:
    """The sessions a desk would make from `(tc, side, record)` in capture-time order (no faces: staff are not told
    apart). For tuning the timings over stored logs."""
    machine = SessionMachine.from_config(config)
    seen = DeskPresence(config)
    events: list[SessionEvent] = []
    for tc, side, record in records:
        customers = seen.observe(tc, side, record)
        events += machine.step(tc, customers, opens=seen.opens)
    return events


def presence_spans(
    records: dict[str, list[dict]], config: dict, tracks: dict[str, set[int]]
) -> list[tuple[float, float, str, int]]:
    """When each of the session's customer `tracks` stood in its camera's customer zone: `(first, last, side, track)`,
    from its first moment there to its last (people step out of the zone and back, and frames go missing; one track
    is one person). `records`: each side's perception records in time order."""
    seen = DeskPresence(config)
    spans: list[tuple[float, float, str, int]] = []
    for side, rows in records.items():
        wanted = set(tracks.get(side) or ())
        open_spans: dict[int, list[float]] = {}
        for record in rows:
            tc = record.get("tc")
            if tc is None:
                continue
            here = seen.observe(float(tc), side, record).get(side, set()) & wanted
            for track in here:
                span = open_spans.setdefault(track, [float(tc), float(tc)])
                span[1] = float(tc)
        spans += [(first, last, side, track) for track, (first, last) in open_spans.items()]
    return sorted(spans)
