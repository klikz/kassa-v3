"""Bitta kassa: ikki kameraning perception loglaridan sessiyalar va hodisalar.

Sof mantiq: baza, kamera va GPU yo'q. Jarayon (`app/desk/main.py`) loglarni o'qib `observe` ga
beradi, tugagan sessiyalarni `finished` dan oladi. Qayta o'ynatish ham shu sinf orqali.

- Sessiya mijoz kassa oldida `customer_min_s` tursa ochiladi; undan oldin kassir bilan qo'l
  uchrashsa darhol ochiladi va qisqa bo'lsa ham tashlanmaydi (salomlashish kelgan zahoti bo'ladi).
- Ochilganda oxirgi `preroll_s` yozuvlar ham hodisa qidiruvidan o'tadi.
- Tugaganda har odam alohida (`people.customers`), hodisa uni qilgan odamniki. Faqat
  ko'rsatiladigan hodisasi (`candidates.shown`) bor odam sessiya bo'ladi.
- Ishdan tashqari vaqtda (`off_hours`) hamma hodisa, kassirning o'ziniki ham, ko'rsatiladi.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from app.desk.candidates import CandidateWatch, MeetWatch, shown
from app.desk.judge import Weights, judge_candidates
from app.desk.people import Customer, People, customers, owners
from app.desk.session import DeskPresence, SessionMachine, is_staff, seated

SIDES = ("cashier", "customer")
EVENT_TYPES = {"hands_meet": "hand_contact", "desk_put": "desk_put", "desk_take": "desk_take",
               "desk_pass": "desk_pass", "desk_cross": "desk_cross"}  # fmt: skip
# Xotira: to'liq yozuvlar faqat oxirgi `RECENT_S` va qo'l uchrashuvlari atrofida saqlanadi;
# sessiya bo'yicha (kim qachon turgan) nuqtalarsiz va siyrak nusxa yetadi.
RECENT_S = 30.0
LIGHT_EVERY_S = 0.4
MEET_PAD_S = 1.5
STRANGER_AGAIN_S = 600.0
STRANGER_GAP_S = 5.0


@dataclass
class Moment:
    """Sessiyaning bitta hodisasi."""

    kind: str  # hands_meet | desk_put | desk_take | desk_pass | desk_cross
    start: float
    end: float
    from_role: str | None
    to_role: str | None
    views: list[str]
    features: dict[str, Any]
    shown: bool
    ambiguous: bool = False
    giver_pid: int | None = None
    candidates: list[Customer] = field(default_factory=list)


@dataclass
class DeskSession:
    """Tugagan sessiya: bitta mijoz va uning hodisalari."""

    till: int | None
    customer: Customer
    moments: list[Moment]
    cashier_pid: int | None
    off_hours: bool
    run: str | None = None

    @property
    def start(self) -> float:
        return min([self.customer.start, *(m.start for m in self.moments)])

    @property
    def end(self) -> float:
        return max([self.customer.end, *(m.end for m in self.moments)])


@dataclass
class Stranger:
    till: int | None
    pid: int
    at: float


class Desk:
    def __init__(
        self,
        config: dict[str, Any],
        off_hours: Callable[[float], bool] | None = None,
        weights: Weights | None = None,
    ) -> None:
        self.config = config
        self.till = config.get("till")
        self.off_hours = off_hours or (lambda _t: False)
        self.weights = weights
        self.machine = SessionMachine.from_config(config)
        self.presence = DeskPresence(config)
        self.watch = CandidateWatch(config)
        self.early = MeetWatch(config)
        self.people = People()
        self.recent: deque[tuple[float, str, dict]] = deque()
        self.light: list[tuple[float, str, dict]] = []  # kim qachon turgani uchun
        self.light_at: dict[str, float] = {}
        self.kept: dict[tuple[float, str], dict] = {}  # uchrashuvlar atrofi, qo'l o'lchovlari uchun
        self.kept_meets = 0
        self.sizes: dict[str, tuple[int, int]] = {}
        self.off = False
        self.seat_since: dict[int, tuple[float, float]] = {}
        self.stranger_sent: dict[int, float] = {}
        self.finished: list[DeskSession] = []
        self.strangers: list[Stranger] = []
        self.last_tc: float | None = None
        self.stats = Counter()

    # --- holat -------------------------------------------------------------------

    @property
    def active_since(self) -> float | None:
        """Ochiq yoki yopilayotgan sessiya boshi (yozuvi saqlanishi kerak bo'lgan vaqt)."""
        if self.machine.state == "idle":
            return None
        return self.machine.start

    def snapshot(self) -> dict[str, Any]:
        """Jonli sahifa uchun."""
        return {
            "till": self.till,
            "state": self.machine.state,
            "since": self.machine.start,
            "meeting": sorted(self.watch.meeting_now()) if self.machine.state == "open" else [],
            "off_hours": self.off,
            "last": self.last_tc,
        }

    # --- har yozuv ---------------------------------------------------------------

    def observe(self, tc: float, side: str, record: dict) -> None:
        self.last_tc = tc
        if record.get("wh"):
            self.sizes[side] = (int(record["wh"][0]), int(record["wh"][1]))
        self.off = bool(self.off_hours(tc))
        self.people.add(tc, side, record)
        keep = float(self.config.get("preroll_s", 10.0))
        self.recent.append((tc, side, record))
        while self.recent and self.recent[0][0] < tc - max(keep, RECENT_S):
            self.recent.popleft()
        here = self.presence.observe(tc, side, record)
        opens = self.presence.opens
        if self.off:
            here = {**here, side: self._everyone(side, record, here.get(side) or set())}
            opens = any(here.values())
        self._stranger(tc, side, record)
        if self.machine.state == "open":
            self._lighten(tc, side, record)
            self._watch(tc, side, record)
            self._keep_meets()
        elif self.machine.state == "closing":
            self._lighten(tc, side, record)
        else:
            self._early(tc, side, record, here)
        for event in self.machine.step(tc, here, opens=opens):
            self._apply(event, tc)
        if self.machine.state == "idle":
            self.people.forget(tc - max(60.0, keep))

    def _lighten(self, tc: float, side: str, record: dict) -> None:
        if tc - self.light_at.get(side, -1e18) < LIGHT_EVERY_S:
            return
        self.light_at[side] = tc
        people = [{"id": p.get("id"), "box": p["box"], "who": p.get("who"),
                   "kp": (p.get("kp") or [])[:17]} for p in record.get("people") or []]  # fmt: skip
        slim = {"tc": tc, "wh": record.get("wh"), "run": record.get("run"), "people": people}
        self.light.append((tc, side, slim))

    def _keep_meets(self) -> None:
        """Yangi topilgan uchrashuv atrofidagi to'liq yozuvlar yakungacha saqlanadi."""
        found = self.watch.found_meets
        for meet in found[self.kept_meets :]:
            for tc, side, record in self.recent:
                if meet.start - MEET_PAD_S <= tc <= meet.end + MEET_PAD_S:
                    self.kept[(tc, side)] = record
        self.kept_meets = len(found)

    def _everyone(self, side: str, record: dict, found: set[int]) -> set[int]:
        """Ishdan tashqari: mijoz tomonida odam bo'lsa u, bo'lmasa kassir joyidagi ham."""
        if found:
            return found
        seat = self.presence.zone(side, "cashier")
        height = float((record.get("wh") or [0, 0])[1])
        return {
            int(p["id"]) for p in record.get("people") or []
            if p.get("id") is not None and seated(p, seat, height, self.till)
        }  # fmt: skip

    def _watch(self, tc: float, side: str, record: dict) -> None:
        tracks = self.machine.tracks.get(side) or set()
        seat = self.presence.zone(side, "cashier")
        if self.off and not self._has_customer(side, record, tracks):
            # xonada faqat kassir: uning o'z harakati ham yoziladi
            seat, record = None, self._plain(record)
        self.watch.step(tc, side, record, seat, tracks, anyone=self.off)
        self.watch.drain()

    def _has_customer(self, side: str, record: dict, tracks: set[int]) -> bool:
        seat = self.presence.zone(side, "cashier")
        height = float((record.get("wh") or [0, 0])[1])
        return any(
            p.get("id") in tracks and not is_staff(p) and not seated(p, seat, height, self.till)
            for p in record.get("people") or []
        )

    @staticmethod
    def _plain(record: dict) -> dict:
        people = [{**p, "who": {k: v for k, v in (p.get("who") or {}).items()
                                if k not in ("staff", "side", "floored")}}
                  for p in record.get("people") or []]  # fmt: skip
        return {**record, "people": people}

    def _early(self, tc: float, side: str, record: dict, here: dict[str, set[int]]) -> None:
        """Sessiya ochilmasdan oldingi qo'l uchrashuvi (kassir bilan): sessiya darhol ochiladi."""
        seat = self.presence.zone(side, "cashier")
        height = float((record.get("wh") or [0, 0])[1])
        cashiers = {
            int(p["id"]) for p in record.get("people") or []
            if p.get("id") is not None and (is_staff(p) or seated(p, seat, height, self.till))
        }  # fmt: skip
        for meet in self.early.step(tc, side, record, cashiers, here.get(side) or set()):
            if meet.giver_role != "cashier":
                continue
            found = {s: set(t) for s, t in here.items()}
            found.setdefault(side, set()).add(meet.customer_track)
            for event in self.machine.force_open(tc, meet.start, found):
                self._apply(event, tc)
            return

    # --- sessiya holati ----------------------------------------------------------

    def _apply(self, event, tc: float) -> None:
        if event.kind == "open":
            self.watch.reset()
            self.early = MeetWatch(self.config)
            self.light, self.light_at, self.kept, self.kept_meets = [], {}, {}, 0
            for at, side, record in list(self.recent):
                if at >= event.start - float(self.config.get("preroll_s", 10.0)):
                    self._lighten(at, side, record)
                    self._watch(at, side, record)
            self._keep_meets()
        elif event.kind == "discard":
            # ko'rsatiladigan hodisasi bo'lsa qisqa turish ham sessiya
            if not self._finish(event, tc, only_shown=True):
                self.stats["discarded"] += 1
        elif event.kind == "finalize":
            self._finish(event, tc)

    def _finish(self, event, tc: float, only_shown: bool = False) -> bool:
        self._keep_meets()
        found = self.watch.take(tc)
        if found:
            full = {**self.kept, **{(at, side): rec for at, side, rec in self.recent}}
            rows = [(at, side, rec) for (at, side), rec in full.items()]
            judge_candidates(found, sorted(rows, key=lambda r: r[0]), self.weights)
        end = (event.end or tc) + 1.0
        by_side: dict[str, list[dict]] = {s: [] for s in SIDES}
        for at, side, record in self.light:
            if at <= end:
                by_side[side].append(record)
        self.light, self.kept, self.kept_meets = [], {}, 0
        config = self.config
        if self.off:  # kassir tomonidagilar ham "mijoz": joy bo'yicha emas, trek bo'yicha
            config = {**config, "till": None}
        people = customers(by_side, config, event.tracks, self.people)
        if not people and found:
            people = self._from_events(found, event)
        sessions = self._split(found, people, event)
        self.finished += sessions
        self.stats["sessions"] += len(sessions)
        self.machine.keep = False
        return bool(sessions)

    def _from_events(self, found: list[dict], event) -> list[Customer]:
        """Zonada turgani ko'rinmagan, lekin qo'li uchrashgan odam (masalan ishdan tashqari)."""
        keys = set()
        for item in found:
            for side, view in (item.get("features") or {}).items():
                if side in SIDES and isinstance(view, dict):
                    track = view.get("taker", view.get("track"))
                    if track is not None:
                        keys.add((side, int(track)))
        if not keys:
            return []
        infos = [self.people.tracks[k] for k in keys if k in self.people.tracks]
        pid = next((i.pid for i in infos if i.pid is not None), None)
        return [Customer(keys, event.start, event.end or event.at, pid,
                         {i.sid for i in infos} - {None},
                         next((i.db for i in infos if i.db), None))]  # fmt: skip

    def _split(self, found: list[dict], people: list[Customer], event) -> list[DeskSession]:
        by: dict[int, list[Moment]] = {}
        for item in found:
            who = owners(item, people)
            if not who:
                continue
            m = self._moment(item)
            m.ambiguous, m.candidates = len(who) > 1, who
            by.setdefault(id(who[0]), []).append(m)
        cashier = self._cashier(event)
        out = []
        for c in people:
            moments = sorted(by.get(id(c), []), key=lambda m: m.start)
            if any(m.shown for m in moments):
                out.append(DeskSession(self.till, c, moments, cashier, self.off))
        return out

    def _moment(self, item: dict) -> Moment:
        features = item.get("features") or {}
        giver = None
        role = item.get("from_role")
        if item["kind"] == "hands_meet":
            for side in SIDES:
                view = features.get(side)
                info = self.people.info(side, view.get("giver")) if view else None
                if info is None:
                    continue
                if info.is_staff or info.cashier * 2 >= max(1, info.seen):
                    role = "cashier"
                giver = giver or info.pid
            if role == "cashier":
                giver = None
        visible = shown(item["kind"], item.get("to_role"), item.get("views"))
        return Moment(
            item["kind"], float(item["start"]), float(item.get("end") or item["start"]),
            role, item.get("to_role"), sorted(item.get("views") or []), features,
            visible or self.off, giver_pid=giver,
        )  # fmt: skip

    def _cashier(self, event) -> int | None:
        """Sessiya paytida kassir joyida eng ko'p turgan tanilgan xodim."""
        seen: Counter = Counter()
        for info in self.people.tracks.values():
            if info.pid is not None and info.is_staff and info.last >= (event.start or 0) - 5:
                seen[info.pid] += max(info.cashier, 1)
        return seen.most_common(1)[0][0] if seen else None

    # --- begona odam kassir joyida -------------------------------------------------

    def _stranger(self, tc: float, side: str, record: dict) -> None:
        """Yuzidan tanilgan, lekin xodim bo'lmagan odam kassir joyida `stranger_s` turdi."""
        if self.off:
            self.seat_since.clear()
            return
        seat = self.presence.zone(side, "cashier")
        height = float((record.get("wh") or [0, 0])[1])
        for p in record.get("people") or []:
            who = p.get("who") or {}
            pid = who.get("pid")
            if (pid is None or who.get("method") != "YUZ" or is_staff(p)
                    or not seated(p, seat, height, self.till)):  # fmt: skip
                continue
            first, last = self.seat_since.get(pid, (tc, tc))
            if tc - last > STRANGER_GAP_S:
                first = tc
            self.seat_since[pid] = (first, tc)
            if tc - first < float(self.config.get("stranger_s", 30.0)):
                continue
            if tc - self.stranger_sent.get(pid, -1e18) >= STRANGER_AGAIN_S:
                self.stranger_sent[pid] = tc
                self.strangers.append(Stranger(self.till, pid, tc))

    # --- tugatish ------------------------------------------------------------------

    def flush(self) -> None:
        """Yozuvlar tugadi (qayta o'ynatish): ochiq sessiya yakunlanadi."""
        if self.last_tc is None or self.machine.state == "idle":
            return
        m = self.machine
        wait = m.leave_s + m.return_s + 1.0
        for dt in (m.leave_s + 0.5, wait):
            for event in m.step((m.last_seen or self.last_tc) + dt, {}):
                self._apply(event, self.last_tc)


def replay(records: Iterable[tuple[float, str, dict]], config: dict[str, Any],
           weights: Weights | None = None,
           off_hours: Callable[[float], bool] | None = None) -> list[DeskSession]:  # fmt: skip
    """Yozib olingan loglardan sessiyalar (GPU va bazasiz)."""
    desk = Desk(config, off_hours, weights)
    for tc, side, record in records:
        desk.observe(tc, side, record)
    desk.flush()
    return desk.finished
