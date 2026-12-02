"""Sessiyadagi odamlar: qaysi kamera trekining egasi kim va kassada kim qachon turgan.

Perception logdagi `who` (yuz, tashrif, umumiy trek) kadr sayin o'zgarishi mumkin, shuning uchun
trek egasi ko'pchilik ovoz bilan aniqlanadi. Bir odam ikki kamerada ikki trek, uzilib qaytsa yana
bir trek: ular shaxs, tashrif yoki umumiy trek bo'yicha birlashadi. Yuzidan ikki xil shaxs deb
tanilgan treklar hech qachon birlashmaydi.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from app.desk.session import presence_spans

TRUSTED = {"YUZ", "SESSIYA", "TANA"}  # shaxs faqat shu usullar bilan
Key = tuple[str, int]  # (tomon, trek)
MIN_SHARE = 0.5  # shaxs trek kadrlarining shuncha ulushida bir xil bo'lsin


@dataclass
class TrackInfo:
    """Bitta kamera trekining log bo'yicha yig'indisi."""

    seen: int = 0
    first: float = 0.0
    last: float = 0.0
    pids: Counter = field(default_factory=Counter)
    sids: Counter = field(default_factory=Counter)
    gids: Counter = field(default_factory=Counter)
    dbs: Counter = field(default_factory=Counter)
    names: dict[int, str] = field(default_factory=dict)
    staff: int = 0
    cashier: int = 0  # kassir tomonida turgan kadrlar

    def add(self, tc: float, run: str, who: dict[str, Any]) -> None:
        if not self.seen:
            self.first = tc
        self.last = tc
        self.seen += 1
        if who.get("pid") is not None and who.get("method") in TRUSTED:
            self.pids[who["pid"]] += 1
            if who.get("name"):
                self.names[who["pid"]] = who["name"]
        if who.get("sid") is not None:
            self.sids[(run, who["sid"])] += 1
        if who.get("gid") is not None:
            self.gids[(run, who["gid"])] += 1
        if who.get("db") is not None:
            self.dbs[who["db"]] += 1
        self.staff += bool(who.get("staff"))
        self.cashier += who.get("side") == "cashier"

    @staticmethod
    def _top(c: Counter, share: float = 0.0):
        if not c:
            return None
        key, n = c.most_common(1)[0]
        return key if n >= share * sum(c.values()) else None

    @property
    def pid(self) -> int | None:
        return self._top(self.pids, MIN_SHARE)

    @property
    def sid(self):
        return self._top(self.sids, MIN_SHARE)

    @property
    def gid(self):
        return self._top(self.gids, MIN_SHARE)

    @property
    def db(self) -> int | None:
        return self._top(self.dbs)

    @property
    def is_staff(self) -> bool:
        return self.staff * 2 >= max(1, self.seen)


class People:
    """Ochiq sessiya davomida ko'ringan treklar."""

    def __init__(self) -> None:
        self.tracks: dict[Key, TrackInfo] = {}

    def add(self, tc: float, side: str, record: dict) -> None:
        run = record.get("run") or ""
        for person in record.get("people") or []:
            if person.get("id") is not None:
                info = self.tracks.setdefault((side, int(person["id"])), TrackInfo())
                info.add(tc, run, person.get("who") or {})

    def info(self, side: str, track: int | None) -> TrackInfo | None:
        return None if track is None else self.tracks.get((side, int(track)))

    def forget(self, before: float) -> None:
        for key in [k for k, t in self.tracks.items() if t.last < before]:
            del self.tracks[key]


@dataclass
class Customer:
    """Kassada xizmat ko'rgan bitta odam."""

    tracks: set[Key]
    start: float
    end: float
    pid: int | None = None
    sids: set = field(default_factory=set)
    db: int | None = None  # vision tashrifi bazaga yozilgan bo'lsa (ishdan tashqari)

    def has(self, side: str, track: int | None) -> bool:
        return track is not None and (side, int(track)) in self.tracks


def _linked(a: TrackInfo, b: TrackInfo) -> bool:
    """Ikki trek bir odammi."""
    if a.pid is not None and b.pid is not None:
        return a.pid == b.pid
    if a.sid is not None and a.sid == b.sid:
        return True
    return a.gid is not None and a.gid == b.gid


# Ikki odam bir vaqtda kamida shuncha (s) birga tursa har xil odam; bir kamerada bir vaqtda
# ko'ringan ikki trek hech qachon bir odam emas.
TOGETHER_S = 1.0


def _overlap(a: tuple[float, float], b: tuple[float, float]) -> float:
    return min(a[1], b[1]) - max(a[0], b[0])


def customers(records: dict[str, list[dict]], config: dict, tracks: dict[str, set[int]],
              people: People) -> list[Customer]:  # fmt: skip
    """Sessiya davomida kassa oldida turganlar, har biri alohida, kelgan tartibida."""
    spans = presence_spans(records, config, tracks)
    items = []
    for first, last, side, track in spans:
        info = people.info(side, track) or TrackInfo()
        if not info.is_staff:
            items.append((side, track, first, last, info))
    # bilinadigan bog'lanishlar bo'yicha guruhlash
    groups: list[list[tuple]] = []
    for it in sorted(items, key=lambda x: (x[4].pid is None, x[2])):
        for g in groups:
            pids = {x[4].pid for x in g} - {None}
            if it[4].pid is not None and pids and it[4].pid not in pids:
                continue
            clash = any(
                x[0] == it[0] and x[1] != it[1] and _overlap(x[2:4], it[2:4]) > TOGETHER_S
                for x in g
            )
            if not clash and any(_linked(x[4], it[4]) for x in g):
                g.append(it)
                break
        else:
            groups.append([it])
    groups = _join_unknown(groups)
    out = []
    for g in groups:
        pid = next((x[4].pid for x in g if x[4].pid is not None), None)
        out.append(Customer(
            {(x[0], x[1]) for x in g}, min(x[2] for x in g), max(x[3] for x in g), pid,
            {x[4].sid for x in g} - {None}, next((x[4].db for x in g if x[4].db), None),
        ))  # fmt: skip
    return sorted(out, key=lambda c: c.start)


def _known(g: list[tuple]) -> bool:
    return any(x[4].pid is not None or x[4].sid is not None or x[4].gid is not None for x in g)


def _join_unknown(groups: list[list[tuple]]) -> list[list[tuple]]:
    """Pol xaritasi va yuz hech narsa demagan trek (kalibrovkasiz kamera): boshqa kameradagi
    shu paytda turgan yagona odam bilan bir odam. Bir nechta nomzod bo'lsa alohida qoladi."""
    known = [g for g in groups if _known(g)]
    for g in (g for g in groups if not _known(g)):
        side = g[0][0]
        near = []
        for k in known:
            if any(x[0] == side and _overlap(x[2:4], g[0][2:4]) > TOGETHER_S for x in k):
                continue  # shu kamerada u paytda o'z treki bor: boshqa odam
            shared = sum(max(0.0, _overlap(x[2:4], y[2:4])) for x in k for y in g)
            total = sum(y[3] - y[2] for y in g)
            if shared >= 0.5 * max(total, 0.1):
                near.append(k)
        if len(near) == 1:
            near[0].extend(g)
        else:
            known.append(g)
    return known


def owners(event: dict, found: list[Customer]) -> list[Customer]:
    """Hodisani qilgan mijoz(lar): ikkala kamera bir odamni ko'rsatsa bitta, kelishmasa bir
    nechta (noaniq), hech biri topilmasa o'sha paytda turganlar."""
    votes: Counter = Counter()
    for side, view in (event.get("features") or {}).items():
        if side not in ("cashier", "customer") or not isinstance(view, dict):
            continue
        track = view.get("taker") if event["kind"] == "hands_meet" else view.get("track")
        for i, c in enumerate(found):
            if c.has(side, track):
                votes[i] += 1
    if votes:
        top = votes.most_common()
        return [found[i] for i, n in top if n == top[0][1]]
    at = [c for c in found if c.start - 2 <= event["start"] <= c.end + 2]
    if at:
        return at
    return sorted(found, key=lambda c: min(abs(c.start - event["start"]),
                                           abs(c.end - event["start"])))[:1]  # fmt: skip
