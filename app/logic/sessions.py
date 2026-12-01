"""Sessiya menejeri: xonaga kirgan har bir odamning tashrifi (modelga va bazaga bog'liq emas).

Kirish ma'lumoti: pol xaritasidagi umumiy treklar (`app/logic/fusion.py`), har birida joy,
yuz bo'yicha shaxs (bo'lsa) va kiyim profili (tashqi o'xshashlik funksiyasi orqali).

Bu yerdagi "sessiya" xotiradagi tashrif: hamma kuzatiladi (shaxsni bog'lash uchun). Bazaga u
faqat tasdiqlangan hodisa bo'lgandagina yoziladi (`app/storage/sessions.py`).

Qoidalar (bitta tashrif = bitta sessiya):
- Yangi sessiya faqat ikki holda: umumiy trek eshik zonasida paydo bo'lsa yoki eshik chizig'ini
  ichkariga kesib o'tsa (`KUZATUV`); yoki eshikda o'tkazib yuborilgan, yuzi tanilgan **mijozning**
  ochiq sessiyasi bo'lmasa (`YUZ`). Birga kirganlar alohida treklar bo'lsa, alohida sessiyalar.
- Chiqish: eshik chizig'ini tashqariga kesib o'tadi yoki eshik zonasida yo'qoladi. Sessiya
  darhol yopilmaydi: `return_s` ichida qaytib kirsa va yuz yoki kiyim mos kelsa o'sha sessiya
  davom etadi; aks holda chiqish vaqti bilan yopiladi. Kutish paytida kassa oldiga (stolning
  mijoz tomoni, chetidan `desk_front_m` gacha) boshqa odam kelsa sessiya darhol chiqish vaqti
  bilan yopiladi: navbatdagi mijoz keldi, oldingisi qaytmaydi.
- Xona o'rtasida paydo bo'lgan trek yangi sessiya ochmaydi, u mavjudiga ulanadi: o'sha yuzli
  ochiq sessiyaga; "egasiz" (treki yo'qolgan) sessiyaga Hungarian bilan (`KIYIM`, `JOY`,
  nomzodlar farqi kichik bo'lsa `NOANIQ`); yonidagi faol sessiyaga qo'shimcha trek sifatida
  (bir odam ikki marta kuzatilgan). Mos kelmasa sessiyasiz qoladi va keyin qayta uriniladi.
- Sessiya shaxsi (mijoz) birinchi ko'ringan yuz bilan emas, ovoz bilan aniqlanadi: sessiyadagi
  har trek yuz bo'yicha tanilgan shaxsiga ko'ringan vaqti bilan ovoz beradi (eshikdan kirgan
  yoki yuz bilan qo'shilgan trek to'liq, kiyim bo'yicha qo'shilgani yarim, joy bo'yicha
  qo'shilgani chorak og'irlikda, noaniq qo'shilgani bermaydi). Shaxs: eng ko'p ovozli,
  ikkinchisidan `person_dominance` marta ko'p bo'lsa. Trekning yuz qarori bekor qilinsa uning
  o'sha shaxsga ovozlari o'chiriladi.
- Bitta shaxsda bitta ochiq sessiya: ikkinchisida o'sha shaxs aniqlansa yangisi eskisiga
  qo'shiladi.
- Yuz har doim ustun: trek yuzi sessiya shaxsidan boshqa bo'lsa, trek qanday bog'langanidan
  qat'i nazar sessiyadan ajratiladi va qaytadan biriktiriladi (tarix saqlanadi). Bu umumiy trek
  boshqa odamga o'tib ketganda (chiqib ketgan odam o'rnida kelgan yangi mijoz) ham ishlaydi.
- Kutish joyidagi trek: yangi sessiya ochmaydi va boshqa sessiyaga biriktirilmaydi. Sessiyasi
  bor odam kutish joyiga o'tsa sessiya o'zida qoladi; u yerda yo'qolsa keyin faqat yuz yoki
  kiyim bo'yicha davom ettiriladi (joy bo'yicha emas).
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
GUEST = "mehmon"  # shaxs roli (PersonRole.guest): faqat mijozga eshiksiz sessiya ochiladi


class SessionSettings(BaseModel):
    return_s: float = Field(default=120, ge=0, le=3600)  # qisqa chiqib qaytish
    timeout_s: float = Field(default=600, ge=30, le=86400)  # zaxira: N s ko'rinmaslik
    app_threshold: float = Field(default=0.62, ge=0, le=1)
    app_margin: float = Field(default=0.06, ge=0, le=0.5)
    return_app_threshold: float = Field(default=0.70, ge=0, le=1)  # qaytib kirganda kiyim
    loc_scale_m: float = Field(default=1.5, gt=0, le=10)
    loc_scale_s: float = Field(default=30, gt=0, le=3600)
    loc_threshold: float = Field(default=0.35, ge=0, le=1)  # yagona nomzod joy bo'yicha
    split_m: float = Field(default=1.0, gt=0, le=5)  # yonidagi faol sessiyaga qo'shish
    door_rejoin_s: float = Field(default=5, ge=0, le=60)  # eshikda uzilgan trekni qayta ulash
    door_line_ext_m: float = Field(default=0.3, ge=0, le=2)
    pre_event_s: float = Field(default=10, ge=0, le=120)  # sessiya boshi: hodisadan oldin
    post_exit_s: float = Field(default=10, ge=0, le=120)  # video oxiri: chiqib ketgandan keyin
    person_min_s: float = Field(default=0.2, ge=0, le=60)  # shaxs uchun kamida shuncha ovoz (s)
    person_dominance: float = Field(default=2.0, ge=1, le=10)  # ikkinchisidan shuncha marta ko'p
    desk_front_m: float = Field(default=0.8, ge=0, le=3)  # kassa oldi: stol chetidan mijoz tomon


# sessiya shaxsiga ovoz og'irligi: trek sessiyaga qanday bog'langan (NOANIQ ovoz bermaydi)
VOTE_WEIGHT = {KUZATUV: 1.0, YUZ: 1.0, KIYIM: 0.5, JOY: 0.25}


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
    revoked: int | None = None  # yuz qarori bekor qilingan shaxs
    waiting: bool = False  # kutish joyida
    role: str | None = None  # tanilgan shaxsning roli
    behind_desk: bool = False  # pol xaritasida kassa stolining kassir tomonida (stol chetidan nari)
    desk_till: Any = None  # kassa oldida (stolning mijoz tomonida) turibdi: qaysi kassa

    @property
    def staff(self) -> bool:
        """Yuzidan xodim deb tanilgan (kassir va h.k.): mijoz sessiyasiga kirmaydi."""
        return self.person_id is not None and self.role not in (None, GUEST)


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
    waiting: bool = False  # oxirgi marta kutish joyida ko'ringan
    entered_at_door: bool = True
    last_seen: float = 0.0
    last_xy: np.ndarray | None = None
    exit_at: float | None = None  # chiqdi, qaytishi kutilmoqda
    crossed_out: bool = False  # eshik chizig'ini tashqariga kesib o'tgan
    closed_at: float | None = None
    close_reason: str | None = None
    links: list[Link] = field(default_factory=list)
    votes: dict[int, dict[int, float]] = field(default_factory=dict)  # gid -> {shaxs: ovoz}
    desk_till: Any = None  # oxirgi marta qaysi kassa oldida turgan

    def tally(self) -> dict[int, float]:
        out: dict[int, float] = {}
        for by in self.votes.values():
            for pid, v in by.items():
                out[pid] = out.get(pid, 0.0) + v
        return out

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
    kind: str  # open | close | link | unlink | person | merge | resume | exit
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
        self.ts: float | None = None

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
        dt = 0.2 if self.ts is None else float(np.clip(ts - self.ts, 0.2, 1.0))
        self.ts = ts
        for gid in ended:
            self._track_ended(gid, ts)
        new_door: list[TrackState] = []
        new_mid: list[TrackState] = []
        for t in tracks:
            prev = self.prev_xy.get(t.gid)
            self.prev_xy[t.gid] = np.asarray(t.xy, float)
            sid = self.by_gid.get(t.gid)
            if sid is None and (t.waiting or t.staff):
                continue  # xodimga sessiya ochilmaydi va u mijoz sessiyasiga qo'shilmaydi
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
            s.waiting = t.waiting
            if prev is not None:
                c = self.crossing(prev, t.xy)
                if c != 0:
                    s.crossed_out = c < 0
                if c < 0 and s.exit_at is None:
                    s.exit_at = ts
                    self._emit("exit", s, ts, t.gid)
                elif c > 0 and s.exit_at is not None:
                    s.exit_at = None  # eshikdan qaytdi
            if t.revoked is not None:  # bekor qilingan yuz qarori ovozlari ham bekor
                s.votes.get(t.gid, {}).pop(t.revoked, None)
                self._decide_person(s, ts, t.gid)
            if t.staff:
                self._staff_check(s, t, ts)
                continue
            if self._face_check(s, t, ts):
                new_mid.append(t)  # bog'lanish bekor qilindi, qaytadan biriktiriladi
        self._assign_returning(new_door, ts)
        self._assign_mid(new_mid, ts)
        self._next_at_desk(tracks, ts)
        self._vote(tracks, dt, ts)
        self._finalize(ts)
        return self.events

    def _emit(self, kind: str, s: Session, ts: float, gid: int | None = None, **data) -> None:
        self.events.append(SessionEvent(kind, s.sid, ts, gid, data))

    def _open(self, t: TrackState, ts: float, at_door: bool, method: str, **kw) -> Session:
        s = Session(next(self.ids), ts, last_seen=ts, last_xy=np.asarray(t.xy, float),
                    entered_at_door=at_door, **kw)  # fmt: skip
        self.sessions[s.sid] = s
        self._emit("open", s, ts, t.gid, at_door=at_door)
        self._link(s, t, [method], 1.0, ts)
        return s

    def _link(self, s: Session, t: TrackState, methods: list[str], conf: float, ts: float,
              candidates: list[dict] | None = None) -> None:  # fmt: skip
        s.gids.add(t.gid)
        s.waiting = t.waiting
        self.by_gid[t.gid] = s.sid
        s.links.append(Link(t.gid, methods, round(conf, 3), ts, candidates))
        s.last_seen, s.last_xy = ts, np.asarray(t.xy, float)
        if NOANIQ in methods:
            s.ambiguous = True
        self._emit("link", s, ts, t.gid, methods=methods, confidence=round(conf, 3),
                   candidates=candidates)  # fmt: skip

    # --- sessiya shaxsi (ovoz bilan) ----------------------------------------------

    def _vote(self, tracks: list[TrackState], dt: float, ts: float) -> None:
        """Sessiyadagi treklar yuz bo'yicha tanilgan shaxsiga ovoz beradi."""
        touched: dict[int, tuple[Session, int]] = {}
        for t in tracks:
            sid = self.by_gid.get(t.gid)
            if sid is None or t.person_id is None or t.staff:
                continue
            s = self.sessions[sid]
            lk = s.link_of(t.gid)
            w = VOTE_WEIGHT.get(lk.methods[0], 0.0) if lk else 0.0
            if w <= 0 or not s.open:
                continue
            by = s.votes.setdefault(t.gid, {})
            by[t.person_id] = by.get(t.person_id, 0.0) + w * dt
            touched[s.sid] = (s, t.gid)
        for s, gid in touched.values():
            self._decide_person(s, ts, gid)

    def _decide_person(self, s: Session, ts: float, gid: int | None = None) -> None:
        if not s.open:
            return
        cfg = self.cfg
        tally = s.tally()
        ranked = sorted(tally.items(), key=lambda kv: -kv[1])
        best = None
        if ranked:
            pid, v = ranked[0]
            second = ranked[1][1] if len(ranked) > 1 else 0.0
            if v >= cfg.person_min_s and v >= cfg.person_dominance * second:
                best = pid
        if best is None and s.person_id is not None and tally.get(s.person_id, 0.0) > 0:
            return  # hozirgisi hali ovozga ega, yangisi aniq emas: o'zgarmaydi
        if best == s.person_id:
            if best is not None:
                s.person_conf = round(tally[best] / sum(tally.values()), 3)
            return
        if s.person_id is not None:
            old, s.person_id, s.person_conf = s.person_id, None, 0.0
            self._emit("person_revoked", s, ts, gid, person_id=old)
        if best is None:
            return
        s.person_id, s.person_conf = best, round(tally[best] / sum(tally.values()), 3)
        self._emit("person", s, ts, gid, person_id=best, confidence=s.person_conf)
        for other in list(self.sessions.values()):
            if other is not s and other.open and other.person_id == best:
                keep, drop = sorted((s, other), key=lambda x: (x.opened_at, x.sid))
                self._merge(keep, drop, ts)
                s = keep

    def _merge(self, keep: Session, drop: Session, ts: float) -> None:
        """Bir shaxsning ikki sessiyasi: yangisi eskisiga qo'shiladi."""
        for gid in drop.gids:
            self.by_gid[gid] = keep.sid
        keep.gids |= drop.gids
        keep.links += drop.links
        for gid, by in drop.votes.items():
            mine = keep.votes.setdefault(gid, {})
            for pid, v in by.items():
                mine[pid] = mine.get(pid, 0.0) + v
        drop.gids, drop.links, drop.votes = set(), [], {}
        keep.ambiguous |= drop.ambiguous
        if drop.last_seen >= keep.last_seen:
            keep.last_seen, keep.last_xy, keep.waiting = drop.last_seen, drop.last_xy, drop.waiting
            keep.exit_at = drop.exit_at
        if keep.gids:
            keep.exit_at = None
        drop.closed_at, drop.close_reason = ts, "merged"
        self._emit("merge", keep, ts, None, merged=drop.sid)

    def _session_of(self, person_id: int | None) -> Session | None:
        if person_id is None:
            return None
        return next((s for s in self.sessions.values()
                     if s.open and s.person_id == person_id), None)  # fmt: skip

    def _join(self, t: TrackState, s: Session, ts: float, method: str, conf: float) -> None:
        if s.exit_at is not None:
            s.exit_at = None
            self._emit("resume", s, ts, t.gid)
        self._link(s, t, [method], conf, ts)

    def _unlink(self, s: Session, gid: int, ts: float, reason: str) -> None:
        lk = s.link_of(gid)
        if lk:
            lk.superseded, lk.reason = True, reason
        s.gids.discard(gid)
        self.by_gid.pop(gid, None)
        self._emit("unlink", s, ts, gid, reason=reason)

    def _face_check(self, s: Session, t: TrackState, ts: float) -> bool:
        """Yuz ustunligi. True: trek sessiyadan ajratildi (yuzi sessiya shaxsi emas).

        Eshikdan kirib sessiyani ochgan trek ham ajratiladi: umumiy trek chiqib ketgan odamdan
        uning o'rnida kelgan boshqa odamga o'tib ketgan bo'ladi (s420)."""
        if t.person_id is None or s.person_id is None or s.person_id == t.person_id:
            return False
        self._unlink(s, t.gid, ts, "yuz boshqa shaxs")
        return True

    def _staff_check(self, s: Session, t: TrackState, ts: float) -> None:
        """Sessiyadagi trek xodim bo'lib chiqdi. Sessiyani shu trek o'zi ochgan bo'lsa (eshikdan
        kirgan, yuzi keyin tanilgan) bu xodimning tashrifi: shaxsi yoziladi (bazadagisi
        o'chiriladi) va yopiladi. Aks holda (joy, kiyim bo'yicha qo'shilgan) trek mijoz
        sessiyasidan ajratiladi, sessiya egasi o'zgarmaydi."""
        lk = s.link_of(t.gid)
        own = (s.gids == {t.gid} and lk is not None and lk.methods[0] in (KUZATUV, YUZ)
               and all(x.gid == t.gid for x in s.links))  # fmt: skip
        if own and s.person_id in (None, t.person_id):
            if s.person_id is None:
                s.person_id, s.person_conf = t.person_id, 1.0
                self._emit("person", s, ts, t.gid, person_id=t.person_id,
                           confidence=t.face_conf)  # fmt: skip
            s.gids.discard(t.gid)
            self.by_gid.pop(t.gid, None)
            self._close(s, ts, "staff")
            return
        self._unlink(s, t.gid, ts, "xodim")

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
            if i in matched:
                continue
            same = self._session_of(t.person_id)
            if same is not None:
                self._join(t, same, ts, YUZ, 1.0)
                continue
            lost = self._lost_nearby(t, ts)
            if lost is not None:
                self._join(t, lost, ts, JOY, 0.5)
                continue
            self._open(t, ts, True, KUZATUV)

    def _lost_nearby(self, t: TrackState, ts: float) -> Session | None:
        """Hozirgina shu yerda treki uzilgan sessiya: eshik yonida turgan odam qayta paydo
        bo'ldi (chiziqni tashqariga kesib chiqib ketganlar bunga kirmaydi)."""
        best, best_d = None, self.cfg.split_m / 2
        for s in self.sessions.values():
            if not s.open or s.gids or s.crossed_out or s.last_xy is None:
                continue
            if ts - s.last_seen > self.cfg.door_rejoin_s:
                continue
            if t.person_id is not None and s.person_id not in (None, t.person_id):
                continue
            if t.behind_desk:
                continue
            d = float(np.linalg.norm(np.asarray(t.xy) - s.last_xy))
            if d < best_d:
                best, best_d = s, d
        return best

    def _scores(self, t: TrackState, s: Session, ts: float) -> tuple[float, str, dict] | None:
        """Egasiz sessiya uchun ball va usul; None = mumkin emas."""
        info: dict[str, Any] = {"sid": s.sid}
        if t.person_id is not None and s.person_id is not None:
            if t.person_id != s.person_id:
                return None
            info["face"] = 1.0
            return 2.0, YUZ, info  # yuz har doim ustun
        if t.behind_desk:
            return None  # stol ortida (kassir joyida): mijoz sessiyasiga faqat yuz bilan
        gap = max(ts - s.last_seen, 0.0)
        dist = float(np.linalg.norm(np.asarray(t.xy) - s.last_xy)) if s.last_xy is not None else 9
        loc = float(np.exp(-dist / self.cfg.loc_scale_m) * np.exp(-gap / self.cfg.loc_scale_s))
        app = self.app_sim(t, s) if self.app_sim else None
        info.update(loc=round(loc, 3), app=None if app is None else round(app, 3))
        if app is None:
            return None if s.waiting else (loc, JOY, info)
        if s.waiting and app < self.cfg.app_threshold:
            return None  # kutish joyida yo'qolgan: joy bo'yicha davom ettirilmaydi
        score = 0.75 * app + 0.25 * loc
        return score, (KIYIM if app >= self.cfg.app_threshold else JOY), info

    def _assign_mid(self, tracks: list[TrackState], ts: float) -> None:
        """Xona o'rtasidagi sessiyasiz treklar: mavjud sessiyaga ulanadi; yangi sessiya faqat
        eshikda o'tkazib yuborilgan, yuzi tanilgan mijozga."""
        rest = []
        for t in tracks:
            same = self._session_of(t.person_id)
            if same is not None:
                self._join(t, same, ts, YUZ, 1.0)
            else:
                rest.append(t)
        cands = [s for s in self.sessions.values() if s.open and not s.gids and s.exit_at is None]
        assigned: set[int] = set()
        if cands and rest:
            S = np.full((len(rest), len(cands)), -1.0)
            info: dict[tuple[int, int], tuple[str, dict]] = {}
            for i, t in enumerate(rest):
                for j, s in enumerate(cands):
                    r = self._scores(t, s, ts)
                    if r is not None:
                        S[i, j] = r[0]
                        info[(i, j)] = (r[1], r[2])
            rows, cols = linear_sum_assignment(-S)
            for i, j in zip(rows, cols, strict=True):
                if S[i, j] < 0 or not cands[j].open:
                    continue
                method, inf = info[(i, j)]
                row = sorted((x for x in S[i] if x >= 0), reverse=True)
                second = row[1] if len(row) > 1 else 0.0
                cand_list = [info[(i, k)][1] for k in range(len(cands)) if (i, k) in info]
                ok = self._accept(method, S[i, j], second, inf)
                if ok is None:
                    continue
                self._link(cands[j], rest[i], [ok], min(S[i, j], 1.0), ts, cand_list)
                assigned.add(i)
        for i, t in enumerate(rest):
            if i in assigned:
                continue
            same = self._session_of(t.person_id)  # shu siklda ochilgan bo'lishi mumkin
            if same is not None:
                self._join(t, same, ts, YUZ, 1.0)
            elif t.person_id is not None and t.role == GUEST:
                self._open(t, ts, False, YUZ)
            else:
                near = self._near_active(t)
                if near is not None:
                    self._link(self.sessions[near], t, [JOY], 0.4, ts)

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
        if t.behind_desk:
            return None
        best, best_d = None, self.cfg.split_m
        for s in self.sessions.values():
            if not s.open or not s.gids or s.last_xy is None or s.waiting:
                continue
            if t.person_id is not None and s.person_id not in (None, t.person_id):
                continue
            d = float(np.linalg.norm(np.asarray(t.xy) - s.last_xy))
            if d < best_d:
                best, best_d = s.sid, d
        return best

    # --- yopish -----------------------------------------------------------------

    def _next_at_desk(self, tracks: list[TrackState], ts: float) -> None:
        """Kassa oldiga boshqa odam keldi: chiqib, qaytishi kutilayotgan sessiya (o'sha kassada
        turgan yoki kassasi noma'lum) chiqish vaqti bilan darhol yopiladi."""
        front = [t for t in tracks if t.desk_till is not None and not t.staff and not t.waiting]
        for t in front:
            sid = self.by_gid.get(t.gid)
            if sid is not None:
                self.sessions[sid].desk_till = t.desk_till
        if not front:
            return
        for s in list(self.sessions.values()):
            if not s.open or s.exit_at is None or s.gids:
                continue
            if any(self.by_gid.get(t.gid) != s.sid and s.desk_till in (None, t.desk_till)
                   for t in front):  # fmt: skip
                self._close(s, s.exit_at, "exit_line", next_at_desk=True)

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

    def _close(self, s: Session, at: float, reason: str, **data) -> None:
        s.closed_at, s.close_reason = at, reason
        self._emit("close", s, at, None, reason=reason, **data)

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
