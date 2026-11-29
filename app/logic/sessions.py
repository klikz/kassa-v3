"""Sessiya menejeri: xonaga kirgan har bir odamning tashrifi (modelga va bazaga bog'liq emas).

Kirish ma'lumoti: pol xaritasidagi umumiy treklar (`app/logic/fusion.py`), har birida joy,
yuz bo'yicha shaxs (bo'lsa) va kiyim profili (tashqi o'xshashlik funksiyasi orqali).

Qoidalar:
- Kirish: umumiy trek eshik zonasida paydo bo'ladi yoki eshik chizig'ini ichkariga kesib o'tadi
  -> yangi sessiya (`KUZATUV`). Birga kirgan odamlar alohida treklar bo'lsa, alohida sessiyalar.
- Chiqish: eshik chizig'ini tashqariga kesib o'tadi yoki eshik zonasida yo'qoladi. Sessiya
  darhol yopilmaydi: `return_s` ichida qaytib kirsa va yuz yoki kiyim mos kelsa o'sha sessiya
  davom etadi; aks holda chiqish vaqti bilan yopiladi.
- Trek xona o'rtasida yo'qolsa sessiya "egasiz" qoladi; yangi paydo bo'lgan trek egasiz
  sessiyalarga Hungarian bilan biriktiriladi: yuz (`YUZ`), kiyim (`KIYIM`), joy va vaqt (`JOY`).
  Nomzodlar farqi kichik bo'lsa (o'xshash kiyim) eng yaxshisiga `NOANIQ` bilan bog'lanadi.
- Faol trek yonida yangi trek paydo bo'lsa va egasiz sessiya mos kelmasa: birga kirib keyin
  ajralgan odamlar -> sessiya bo'linadi, ikkalasi `NOANIQ`.
- Yuz har doim ustun: trek yuzi sessiya yuzidan boshqa shaxs bo'lsa, kiyim/joy bo'yicha qilingan
  bog'lanish bekor qilinadi va trek qaytadan biriktiriladi (tarix saqlanadi).
- Zaxira: sessiya `timeout_s` davomida hech qayerda ko'rinmasa, oxirgi ko'ringan vaqt bilan
  yopiladi.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from scipy.optimize import linear_sum_assignment

SETTINGS_KEY = "sessions"

YUZ, KIYIM, KUZATUV, JOY, NOANIQ = "YUZ", "KIYIM", "KUZATUV", "JOY", "NOANIQ"


class SessionSettings(BaseModel):
    return_s: float = Field(default=120, ge=0, le=3600)  # qisqa chiqib qaytish
    timeout_s: float = Field(default=600, ge=30, le=86400)  # zaxira: N s ko'rinmaslik
    app_threshold: float = Field(default=0.62, ge=0, le=1)
    app_margin: float = Field(default=0.06, ge=0, le=0.5)
    return_app_threshold: float = Field(default=0.70, ge=0, le=1)  # qaytib kirganda kiyim
    loc_scale_m: float = Field(default=1.5, gt=0, le=10)
    loc_scale_s: float = Field(default=30, gt=0, le=3600)
    loc_threshold: float = Field(default=0.35, ge=0, le=1)  # yagona nomzod joy bo'yicha
    split_m: float = Field(default=1.0, gt=0, le=5)
    door_line_ext_m: float = Field(default=0.3, ge=0, le=2)


@dataclass
class Door:
    zone: np.ndarray  # (4, 2) eshikdan ichkariga zona, metr
    line: np.ndarray  # (2, 2) kirish/chiqish chizig'i
    inward: np.ndarray  # (2,) xona ichiga birlik vektor


@dataclass
class TrackState:
    gid: int
    xy: np.ndarray
    person_id: int | None = None  # yuz bo'yicha
    face_conf: float = 0.0
    extra: Any = None


@dataclass
class Link:
    gid: int
    methods: list[str]
    confidence: float
    at: float
    candidates: list[dict[str, Any]] | None = None
    superseded: bool = False
    reason: str = ""


@dataclass
class Session:
    sid: int
    opened_at: float
    gids: set[int] = field(default_factory=set)
    person_id: int | None = None
    person_conf: float = 0.0
    ambiguous: bool = False
    split_from: int | None = None
    entered_at_door: bool = True
    last_seen: float = 0.0
    last_xy: np.ndarray | None = None
    exit_at: float | None = None  # chiqdi, qaytishi kutilmoqda
    closed_at: float | None = None
    close_reason: str | None = None
    links: list[Link] = field(default_factory=list)

    @property
    def open(self) -> bool:
        return self.closed_at is None

    @property
    def faceless(self) -> bool:
        return self.person_id is None

    def link_of(self, gid: int) -> Link | None:
        for lk in reversed(self.links):
            if lk.gid == gid and not lk.superseded:
                return lk
        return None


@dataclass
class SessionEvent:
    kind: str  # open | close | link | unlink | person | split | resume | exit
    sid: int
    ts: float
    gid: int | None = None
    data: dict[str, Any] = field(default_factory=dict)


def point_in_poly(p: np.ndarray, poly: np.ndarray) -> bool:
    x, y = float(p[0]), float(p[1])
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
            inside = not inside
    return inside


def _cross(a, b) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def segments_intersect(p1, p2, q1, q2) -> bool:
    r, s = p2 - p1, q2 - q1
    den = _cross(r, s)
    if abs(den) < 1e-12:
        return False
    t = _cross(q1 - p1, s) / den
    u = _cross(q1 - p1, r) / den
    return 0 <= t <= 1 and 0 <= u <= 1


class SessionManager:
    def __init__(
        self,
        doors: list[Door],
        cfg: SessionSettings | None = None,
        app_sim: Callable[[TrackState, Session], float | None] | None = None,
    ) -> None:
        self.doors = doors
        self.cfg = cfg or SessionSettings()
        self.app_sim = app_sim
        self.sessions: dict[int, Session] = {}
        self.by_gid: dict[int, int] = {}
        self.prev_xy: dict[int, np.ndarray] = {}
        self.ids = itertools.count(1)
        self.events: list[SessionEvent] = []

    # --- geometriya ------------------------------------------------------------

    def in_door(self, xy: np.ndarray) -> bool:
        return any(point_in_poly(xy, d.zone) for d in self.doors)

    def crossing(self, a: np.ndarray, b: np.ndarray) -> int:
        """+1 ichkariga, -1 tashqariga, 0 kesib o'tmadi."""
        for d in self.doors:
            p1, p2 = d.line
            ext = (p2 - p1) / (np.linalg.norm(p2 - p1) + 1e-9) * self.cfg.door_line_ext_m
            if segments_intersect(a, b, p1 - ext, p2 + ext):
                return 1 if float(np.dot(b - a, d.inward)) > 0 else -1
        return 0

    # --- asosiy sikl ------------------------------------------------------------

    def update(self, tracks: list[TrackState], ended: list[int], ts: float) -> list[SessionEvent]:
        self.events = []
        for gid in ended:
            self._track_ended(gid, ts)
        new_door: list[TrackState] = []
        new_mid: list[TrackState] = []
        for t in tracks:
            prev = self.prev_xy.get(t.gid)
            self.prev_xy[t.gid] = np.asarray(t.xy, float)
            sid = self.by_gid.get(t.gid)
            if sid is None:
                cross = self.crossing(prev, t.xy) if prev is not None else 0
                if cross > 0 or (prev is None and self.in_door(t.xy)):
                    new_door.append(t)
                elif cross < 0 or (prev is not None and self.in_door(t.xy)):
                    continue  # eshik tomon ketayotgan begona trek: kirish emas
                else:
                    new_mid.append(t)
                continue
            s = self.sessions[sid]
            s.last_seen, s.last_xy = ts, np.asarray(t.xy, float)
            if prev is not None:
                c = self.crossing(prev, t.xy)
                if c < 0 and s.exit_at is None:
                    s.exit_at = ts
                    self._emit("exit", s, ts, t.gid)
                elif c > 0 and s.exit_at is not None:
                    s.exit_at = None  # eshikdan qaytdi
            if self._face_check(s, t, ts):
                new_mid.append(t)  # bog'lanish bekor qilindi, qaytadan biriktiriladi
        self._assign_returning(new_door, ts)
        self._assign_mid(new_mid, ts)
        self._finalize(ts)
        return self.events

    def _emit(self, kind: str, s: Session, ts: float, gid: int | None = None, **data) -> None:
        self.events.append(SessionEvent(kind, s.sid, ts, gid, data))

    def _open(self, t: TrackState, ts: float, at_door: bool, method: str, **kw) -> Session:
        s = Session(next(self.ids), ts, last_seen=ts, last_xy=np.asarray(t.xy, float),
                    entered_at_door=at_door, **kw)  # fmt: skip
        self.sessions[s.sid] = s
        self._emit("open", s, ts, t.gid, at_door=at_door, split_from=s.split_from)
        self._link(s, t, [method], 1.0 if method == KUZATUV else 0.5, ts)
        return s

    def _link(self, s: Session, t: TrackState, methods: list[str], conf: float, ts: float,
              candidates: list[dict] | None = None) -> None:  # fmt: skip
        s.gids.add(t.gid)
        self.by_gid[t.gid] = s.sid
        s.links.append(Link(t.gid, methods, round(conf, 3), ts, candidates))
        s.last_seen, s.last_xy = ts, np.asarray(t.xy, float)
        if NOANIQ in methods:
            s.ambiguous = True
        self._emit("link", s, ts, t.gid, methods=methods, confidence=round(conf, 3),
                   candidates=candidates)  # fmt: skip
        if t.person_id is not None and s.person_id is None:
            self._set_person(s, t, ts)

    def _set_person(self, s: Session, t: TrackState, ts: float) -> None:
        s.person_id, s.person_conf = t.person_id, t.face_conf
        self._emit("person", s, ts, t.gid, person_id=t.person_id, confidence=t.face_conf)

    def _unlink(self, s: Session, gid: int, ts: float, reason: str) -> None:
        lk = s.link_of(gid)
        if lk:
            lk.superseded, lk.reason = True, reason
        s.gids.discard(gid)
        self.by_gid.pop(gid, None)
        self._emit("unlink", s, ts, gid, reason=reason)

    def _face_check(self, s: Session, t: TrackState, ts: float) -> bool:
        """Yuz ustunligi. True: trek sessiyadan ajratildi."""
        if t.person_id is None:
            return False
        if s.person_id is None:
            self._set_person(s, t, ts)
            return False
        if s.person_id == t.person_id:
            return False
        lk = s.link_of(t.gid)
        if lk is not None and lk.methods[0] in (KIYIM, JOY, NOANIQ):
            self._unlink(s, t.gid, ts, "yuz boshqa shaxs")
            if not s.gids:
                s.ambiguous = True
            return True
        if not s.ambiguous:
            s.ambiguous = True
            self._emit("ambiguous", s, ts, t.gid, reason="yuz boshqa shaxs",
                       person_id=t.person_id)  # fmt: skip
        return False

    def _track_ended(self, gid: int, ts: float) -> None:
        self.prev_xy.pop(gid, None)
        sid = self.by_gid.pop(gid, None)
        if sid is None:
            return
        s = self.sessions[sid]
        s.gids.discard(gid)
        if s.gids or not s.open:
            return
        if s.exit_at is None and s.last_xy is not None and self.in_door(s.last_xy):
            s.exit_at = s.last_seen  # eshik zonasida yo'qoldi = chiqdi
            self._emit("exit", s, ts, gid)

    # --- yangi treklarni biriktirish ----------------------------------------------

    def _assign_returning(self, tracks: list[TrackState], ts: float) -> None:
        """Eshikdan kirganlar: yaqinda chiqib ketgan sessiyaga qaytdimi (yuz yoki kiyim)."""
        cands = [s for s in self.sessions.values() if s.open and s.exit_at is not None
                 and not s.gids]  # fmt: skip
        matched = set()
        if cands and tracks:
            S = np.zeros((len(tracks), len(cands)))
            meth: dict[tuple[int, int], str] = {}
            for i, t in enumerate(tracks):
                for j, s in enumerate(cands):
                    if t.person_id is not None and s.person_id is not None:
                        S[i, j] = 1.0 if t.person_id == s.person_id else 0.0
                        meth[(i, j)] = YUZ
                        continue
                    a = self.app_sim(t, s) if self.app_sim else None
                    if a is not None and a >= self.cfg.return_app_threshold:
                        S[i, j], meth[(i, j)] = a, KIYIM
            rows, cols = linear_sum_assignment(-S)
            for i, j in zip(rows, cols, strict=True):
                if S[i, j] > 0:
                    s = cands[j]
                    s.exit_at = None
                    self._emit("resume", s, ts, tracks[i].gid)
                    self._link(s, tracks[i], [meth[(i, j)], KUZATUV], S[i, j], ts)
                    matched.add(i)
        for i, t in enumerate(tracks):
            if i not in matched:
                self._open(t, ts, True, KUZATUV)

    def _scores(self, t: TrackState, s: Session, ts: float) -> tuple[float, str, dict] | None:
        """Egasiz sessiya uchun ball va usul; None = mumkin emas."""
        info: dict[str, Any] = {"sid": s.sid}
        if t.person_id is not None and s.person_id is not None:
            if t.person_id != s.person_id:
                return None
            info["face"] = 1.0
            return 2.0, YUZ, info  # yuz har doim ustun
        gap = max(ts - s.last_seen, 0.0)
        dist = float(np.linalg.norm(np.asarray(t.xy) - s.last_xy)) if s.last_xy is not None else 9
        loc = float(np.exp(-dist / self.cfg.loc_scale_m) * np.exp(-gap / self.cfg.loc_scale_s))
        app = self.app_sim(t, s) if self.app_sim else None
        info.update(loc=round(loc, 3), app=None if app is None else round(app, 3))
        if app is None:
            return loc, JOY, info
        score = 0.75 * app + 0.25 * loc
        return score, (KIYIM if app >= self.cfg.app_threshold else JOY), info

    def _assign_mid(self, tracks: list[TrackState], ts: float) -> None:
        if not tracks:
            return
        cands = [s for s in self.sessions.values() if s.open and not s.gids and s.exit_at is None]
        assigned: set[int] = set()
        if cands:
            S = np.full((len(tracks), len(cands)), -1.0)
            info: dict[tuple[int, int], tuple[str, dict]] = {}
            for i, t in enumerate(tracks):
                for j, s in enumerate(cands):
                    r = self._scores(t, s, ts)
                    if r is not None:
                        S[i, j] = r[0]
                        info[(i, j)] = (r[1], r[2])
            rows, cols = linear_sum_assignment(-S)
            for i, j in zip(rows, cols, strict=True):
                if S[i, j] < 0:
                    continue
                method, inf = info[(i, j)]
                row = sorted((x for x in S[i] if x >= 0), reverse=True)
                second = row[1] if len(row) > 1 else 0.0
                cand_list = [info[(i, k)][1] for k in range(len(cands)) if (i, k) in info]
                ok = self._accept(method, S[i, j], second, inf)
                if ok is None:
                    continue  # mos emas: yangi sessiya yoki bo'linish
                self._link(cands[j], tracks[i], [ok], min(S[i, j], 1.0), ts, cand_list)
                assigned.add(i)
        for i, t in enumerate(tracks):
            if i in assigned:
                continue
            near = self._near_active(t)
            if near is not None:
                parent = self.sessions[near]
                parent.ambiguous = True
                s = self._open(t, ts, False, NOANIQ, split_from=parent.sid)
                self._emit("split", parent, ts, t.gid, new_sid=s.sid)
            else:
                self._open(t, ts, False, NOANIQ)  # kirishi ko'rilmagan

    def _accept(self, method: str, score: float, second: float, inf: dict) -> str | None:
        cfg = self.cfg
        if method == YUZ:
            return YUZ
        if method == KIYIM:
            return KIYIM if score - second >= cfg.app_margin else NOANIQ
        # JOY: kiyim yo'q yoki past
        app = inf.get("app")
        if app is not None and app < cfg.app_threshold - 0.15:
            return None  # kiyim aniq boshqa
        if inf.get("loc", 0.0) >= cfg.loc_threshold:
            return JOY if score - second >= cfg.app_margin else NOANIQ
        return None

    def _near_active(self, t: TrackState) -> int | None:
        best, best_d = None, self.cfg.split_m
        for s in self.sessions.values():
            if not s.open or not s.gids or s.last_xy is None:
                continue
            d = float(np.linalg.norm(np.asarray(t.xy) - s.last_xy))
            if d < best_d:
                best, best_d = s.sid, d
        return best

    # --- yopish -----------------------------------------------------------------

    def _finalize(self, ts: float) -> None:
        cfg = self.cfg
        for s in self.sessions.values():
            if not s.open or s.gids:
                continue
            if s.exit_at is not None and ts - s.exit_at >= cfg.return_s:
                self._close(s, s.exit_at, "exit_line")
            elif s.exit_at is None and ts - s.last_seen >= cfg.timeout_s:
                self._close(s, s.last_seen, "timeout")
        # yopilganlarni xotiradan chiqarish (1 soatdan keyin)
        for sid in [k for k, s in self.sessions.items() if s.closed_at and ts - s.closed_at > 3600]:
            del self.sessions[sid]

    def _close(self, s: Session, at: float, reason: str) -> None:
        s.closed_at, s.close_reason = at, reason
        self._emit("close", s, at, None, reason=reason)

    def close_all(self, ts: float, reason: str = "manual") -> list[SessionEvent]:
        self.events = []
        for s in self.sessions.values():
            if s.open:
                self._close(s, s.last_seen or ts, reason)
        return self.events

    def open_sessions(self) -> list[Session]:
        return [s for s in self.sessions.values() if s.open]


def doors_from_plan(fp) -> list[Door]:
    """Chizmadagi eshiklar (`FloorplanData`) -> zona, chiziq va ichkari yo'nalishi."""
    from app.logic.floorplan import door_line, door_zone

    out = []
    for d in fp.doors:
        z = door_zone(d, fp.room)
        inward = (z[3] - z[0]) / (np.linalg.norm(z[3] - z[0]) + 1e-9)
        out.append(Door(zone=z, line=door_line(d, fp.room), inward=inward))
    return out
