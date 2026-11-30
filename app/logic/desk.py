"""Stol hodisalari qoidalari (4-bosqich, o'qitilgan modelsiz). Kadrga nisbiy koordinatalarda.

- Qo'l egasi (T4.1): tana nuqtalari bitta odamga tegishli (RTMPose har odam uchun alohida);
  bilak -> tirsak -> yelka zanjiri tekshiriladi (uzunliklar mos, tirsak ko'rinadi), aks holda
  qo'l hisobga olinmaydi. Odamning roli: sonlari (tana) kassir yoki mijoz tomonida, yoki yuz
  bo'yicha xodim. Qo'l stolga qaysi tomondan kirgani stol o'rta chizig'iga nisbatan.
- Qo'l kontakti (T4.3): ikki odamning qo'llari stol ustida (zona biroz kengaytirilgan) yelka
  enining `contact_ratio` qismidan yaqin, `contact_min_s` davomida -> hodisa (turi aniqlanmaydi).
- Kassir tomoniga o'tish (T4.4): mijoz qo'li stol o'rta chizig'idan kassir tomoniga `cross_margin`
  dan ko'p o'tsa yoki mijoz tanasi kassir tomoni zonasiga kirsa -> yuqori darajali hodisa.
- Stoldan olish va stolga qo'yish (T4.2): stol yuzasi qo'llar kirishidan oldin va chiqqandan keyin
  solishtiriladi; o'zgargan joyda qirralar kamaygan (buyum ketgan) -> "olish", ko'paygan ->
  "qo'yish". Kim qilgani: oxirgi 3 s ichida shu joyga eng yaqin bo'lgan qo'l egasi. Faqat kirgan
  odam (mijoz) harakati yoziladi: kassir yoki xodim bo'lsa, yoki qo'l egasi topilmasa, hodisa yo'q.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, Field

from app.logic.sessions import point_in_poly

SETTINGS_KEY = "desk"
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = 5, 6, 7, 8, 9, 10, 11, 12
ARMS = ((L_SH, L_EL, L_WR), (R_SH, R_EL, R_WR))


class DeskSettings(BaseModel):
    kp_thr: float = Field(default=0.35, ge=0, le=1)
    desk_expand: float = Field(default=0.08, ge=0, le=0.5)  # stol zonasini kengaytirish (ulush)
    contact_ratio: float = Field(default=0.6, gt=0, le=3)  # yelka eniga nisbatan
    contact_min_s: float = Field(default=0.3, ge=0, le=5)
    contact_cooldown_s: float = Field(default=3.0, ge=0, le=60)
    cross_margin: float = Field(default=0.04, ge=0, le=0.5)  # kadr ulushi
    cross_min_s: float = Field(default=0.2, ge=0, le=5)
    take_settle_s: float = Field(default=0.6, ge=0, le=5)  # qo'llar ketgandan keyin kutish
    take_min_area: float = Field(default=0.004, ge=0, le=0.2)  # stol yuzasining ulushi
    take_diff: float = Field(default=25.0, ge=1, le=255)


# --- geometriya ------------------------------------------------------------------------


def side_of(p: np.ndarray, line: np.ndarray) -> float:
    """Chiziqqa nisbatan ishora bilan masofa (kadr ulushi)."""
    a, b = line[0], line[1]
    d = b - a
    n = np.linalg.norm(d) + 1e-9
    return float((d[0] * (p[1] - a[1]) - d[1] * (p[0] - a[0])) / n)


def expand(poly: np.ndarray, k: float) -> np.ndarray:
    c = poly.mean(axis=0)
    return c + (poly - c) * (1 + k)


def derive_divider(desk: np.ndarray, cashier_ref: np.ndarray | None) -> np.ndarray | None:
    """To'rtburchak stolning o'rta chizig'i: kassirga qaragan qirra va qarama-qarshi qirra
    o'rtasidan, ularga parallel. Kassir tomoni noma'lum bo'lsa uzun qirralarga parallel."""
    if len(desk) != 4:
        return None
    edges = [(desk[i], desk[(i + 1) % 4]) for i in range(4)]
    mids = [(a + b) / 2 for a, b in edges]
    if cashier_ref is not None:
        k = int(np.argmin([np.linalg.norm(m - cashier_ref) for m in mids]))
    else:
        k = int(np.argmax([np.linalg.norm(b - a) for a, b in edges]))
    # kassir qirrasi k, qarama-qarshisi k+2; o'rta chiziq qolgan ikki qirra o'rtalari orqali
    return np.array([mids[(k + 1) % 4], mids[(k + 3) % 4]])


@dataclass
class DeskGeometry:
    desk: np.ndarray  # (N, 2) stol yuzasi
    divider: np.ndarray | None  # (2, 2) stol o'rtasi
    cashier_side: np.ndarray | None  # pol: kassir turadigan joy
    customer_side: np.ndarray | None
    cashier_sign: float = 1.0  # divider'ning qaysi tomoni kassirniki

    @classmethod
    def from_zones(cls, zones: list[dict[str, Any]]) -> DeskGeometry | None:
        get = {z["purpose"]: np.asarray(z["points"], np.float64) for z in zones}
        auto = {z["purpose"]: z.get("auto", True) for z in zones}
        if "desk" not in get:
            return None
        if not auto.get("desk", True) and auto.get("desk_divider", True):
            # stol qo'lda chizilgan, o'rta chiziq avtomatik (pol balandligida) bo'lsa mos
            # kelmaydi: o'rta chiziq qo'lda chizilgan to'rtburchakdan hisoblanadi
            ref = get.get("cashier_side")
            div = derive_divider(get["desk"], ref.mean(0) if ref is not None else None)
            if div is not None:
                get["desk_divider"] = div
        g = cls(get["desk"], get.get("desk_divider"), get.get("cashier_side"),
                get.get("customer_side"))  # fmt: skip
        if g.divider is not None:
            ref = g.cashier_side.mean(0) if g.cashier_side is not None else None
            if ref is None and g.customer_side is not None:
                g.cashier_sign = -np.sign(side_of(g.customer_side.mean(0), g.divider)) or 1.0
            elif ref is not None:
                g.cashier_sign = np.sign(side_of(ref, g.divider)) or 1.0
        return g

    def cashier_depth(self, p: np.ndarray) -> float:
        """Nuqta stol o'rtasidan kassir tomoniga qancha o'tgan (manfiy: mijoz tomonida)."""
        if self.divider is None:
            return 0.0
        return self.cashier_sign * side_of(p, self.divider)


# --- odamlar va qo'llar ----------------------------------------------------------------


@dataclass
class Person:
    track_id: int
    kps: np.ndarray  # (17, 3) kadrga nisbiy x, y + ishonch
    box: np.ndarray  # (4,) kadrga nisbiy
    staff: bool = False  # yuz bo'yicha kassir/xodim
    person_id: int | None = None
    session_id: int | None = None


def person_role(p: Person, g: DeskGeometry, thr: float) -> str | None:
    """ "cashier" | "customer" | None. Tana (son yoki yelka o'rtasi) qaysi tomonda."""
    k = p.kps
    pts = [k[i, :2] for i in (L_HIP, R_HIP) if k[i, 2] >= thr]
    if not pts:
        pts = [k[i, :2] for i in (L_SH, R_SH) if k[i, 2] >= thr]
    if not pts:
        return "cashier" if p.staff else None
    c = np.mean(pts, axis=0)
    if g.cashier_side is not None and point_in_poly(c, g.cashier_side):
        return "cashier"
    if g.customer_side is not None and point_in_poly(c, g.customer_side):
        return "customer"
    if g.divider is not None:
        return "cashier" if g.cashier_depth(c) > 0 else "customer"
    return "cashier" if p.staff else None


def arm_ok(k: np.ndarray, arm: tuple[int, int, int], thr: float) -> bool:
    """Bilak-tirsak-yelka zanjiri ishonchli va uzunliklar odam qo'liga mos."""
    sh, el, wr = arm
    if min(k[sh, 2], k[el, 2], k[wr, 2]) < thr:
        return False
    upper = np.linalg.norm(k[el, :2] - k[sh, :2])
    fore = np.linalg.norm(k[wr, :2] - k[el, :2])
    if upper < 1e-4 or fore < 1e-4:
        return False
    return 0.35 <= fore / upper <= 2.8


def shoulder_width(k: np.ndarray, thr: float) -> float:
    if min(k[L_SH, 2], k[R_SH, 2]) >= thr:
        return float(np.linalg.norm(k[L_SH, :2] - k[R_SH, :2]))
    return 0.0


@dataclass
class Hand:
    track_id: int
    side: str  # "L" | "R"
    pt: np.ndarray
    role: str | None
    on_desk: bool
    depth: float  # kassir tomoniga o'tish (kadr ulushi)
    scale: float  # yelka eni


@dataclass
class DeskEvent:
    kind: str  # hand_contact | desk_cross | desk_take
    start: float
    end: float
    persons: list[dict[str, Any]]  # [{track_id, role, person_id, session_id}]
    confidence: float
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class _Contact:
    since: float
    last: float
    min_dist: float
    reported: bool = False


class DeskTracker:
    """Bitta kassa kamerasi uchun holat va qoidalar."""

    def __init__(self, camera_id: str, geom: DeskGeometry, cfg: DeskSettings | None = None):
        self.camera_id = camera_id
        self.g = geom
        self.cfg = cfg or DeskSettings()
        self.desk_x = expand(geom.desk, self.cfg.desk_expand)
        self.contacts: dict[tuple[int, int], _Contact] = {}
        self.cooldown: dict[tuple[int, int], float] = {}
        self.cross_since: dict[int, float] = {}
        self.crossed: set[int] = set()
        self.last_hand_at: dict[int, tuple[float, np.ndarray]] = {}  # track -> (vaqt, nuqta)
        self.before: np.ndarray | None = None  # qo'lsiz stol yuzasi (kulrang)
        self.hands_left_at: float | None = None
        self.had_hands = False
        self.mask: np.ndarray | None = None
        self.persons: dict[int, Person] = {}
        self.crossed_customers: set[int] = set()  # mijoz deb ko'rilgan treklar
        self.roles: dict[int, str | None] = {}  # trekning oxirgi ma'lum roli
        self.known: dict[int, Person] = {}  # oxirgi ko'rilgan holati (stoldan ketgan bo'lsa ham)
        self.seen_at: dict[int, float] = {}

    # --- qo'llar ------------------------------------------------------------------

    def hands(self, people: list[Person]) -> list[Hand]:
        thr = self.cfg.kp_thr
        out = []
        for p in people:
            role = person_role(p, self.g, thr) or self.roles.get(p.track_id)
            self.roles[p.track_id] = role
            sw = shoulder_width(p.kps, thr) or float(p.box[2] - p.box[0]) * 0.4
            for arm, side in zip(ARMS, "LR", strict=True):
                if not arm_ok(p.kps, arm, thr):
                    continue
                wr = p.kps[arm[2], :2]
                out.append(Hand(p.track_id, side, wr, role, point_in_poly(wr, self.desk_x),
                                self.g.cashier_depth(wr), sw))  # fmt: skip
        return out

    def _pinfo(self, tid: int, role: str | None) -> dict[str, Any]:
        p = self.persons.get(tid) or self.known.get(tid)
        return {
            "track_id": tid, "role": role, "person_id": p.person_id if p else None,
            "session_id": p.session_id if p else None, "staff": bool(p and p.staff),
        }  # fmt: skip

    # --- har kadr -----------------------------------------------------------------

    def update(self, people: list[Person], ts: float, frame: np.ndarray | None = None
               ) -> list[DeskEvent]:  # fmt: skip
        self.persons = {p.track_id: p for p in people}
        self.known.update(self.persons)
        for tid in self.persons:
            self.seen_at[tid] = ts
        for tid in [t for t, x in self.seen_at.items() if ts - x > 60]:  # eskilarini unutish
            for d in (self.seen_at, self.known, self.roles, self.last_hand_at):
                d.pop(tid, None)
            self.crossed_customers.discard(tid)
        hs = self.hands(people)
        out: list[DeskEvent] = []
        for h in hs:
            if h.on_desk:
                self.last_hand_at[h.track_id] = (ts, h.pt)
        out += self._contacts(hs, ts)
        out += self._crossing(people, hs, ts)
        if frame is not None:
            ev = self._surface(frame, any(h.on_desk for h in hs), ts)
            if ev:
                out.append(ev)
        return out

    def _contacts(self, hs: list[Hand], ts: float) -> list[DeskEvent]:
        cfg = self.cfg
        out = []
        seen = set()
        on = [h for h in hs if h.on_desk]
        for i, a in enumerate(on):
            for b in on[i + 1 :]:
                if a.track_id == b.track_id:
                    continue
                key = tuple(sorted((a.track_id, b.track_id)))
                d = float(np.linalg.norm(a.pt - b.pt)) / max((a.scale + b.scale) / 2, 1e-4)
                if d > cfg.contact_ratio:
                    continue
                seen.add(key)
                c = self.contacts.get(key)
                if c is None:
                    c = self.contacts[key] = _Contact(ts, ts, d)
                c.last, c.min_dist = ts, min(c.min_dist, d)
                cooled = ts - self.cooldown.get(key, -1e9) >= cfg.contact_cooldown_s
                if not c.reported and ts - c.since >= cfg.contact_min_s and cooled:
                    c.reported = True
                    self.cooldown[key] = ts
                    roles = {a.track_id: a.role, b.track_id: b.role}
                    conf = float(np.clip(1.2 - c.min_dist / cfg.contact_ratio, 0.3, 0.95))
                    if roles[a.track_id] == roles[b.track_id]:
                        conf *= 0.6  # ikkalasi bir tomonda: kassir-mijoz emas
                    out.append(DeskEvent(
                        "hand_contact", c.since, ts,
                        [self._pinfo(t, r) for t, r in roles.items()], round(conf, 3),
                        {"min_dist": round(c.min_dist, 3)},
                    ))  # fmt: skip
        for key in [k for k, c in self.contacts.items() if k not in seen and ts - c.last > 0.5]:
            del self.contacts[key]
        return out

    def _crossing(self, people: list[Person], hs: list[Hand], ts: float) -> list[DeskEvent]:
        cfg = self.cfg
        out = []
        active = set()
        for h in hs:
            if h.role == "customer" and h.on_desk and h.depth > cfg.cross_margin:
                active.add(h.track_id)
        for p in people:  # mijoz tanasi kassir tomonida
            if (self.g.cashier_side is not None and not p.staff
                    and person_role(p, self.g, cfg.kp_thr) == "cashier"
                    and p.track_id in self.crossed_customers):  # fmt: skip
                active.add(p.track_id)
        for tid in active:
            since = self.cross_since.setdefault(tid, ts)
            if tid not in self.crossed and ts - since >= cfg.cross_min_s:
                self.crossed.add(tid)
                depth = max((h.depth for h in hs if h.track_id == tid), default=0.0)
                out.append(DeskEvent("desk_cross", since, ts, [self._pinfo(tid, "customer")],
                                     0.8, {"depth": round(depth, 3)}))  # fmt: skip
        for tid in [t for t in self.cross_since if t not in active]:
            del self.cross_since[tid]
            self.crossed.discard(tid)
        # mijoz deb ko'rilgan treklar (keyin kassir tomoniga o'tsa ham mijoz)
        for h in hs:
            if h.role == "customer":
                self.crossed_customers.add(h.track_id)
        return out

    def _desk_gray(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        if self.mask is None or self.mask.shape != (h // 4, w // 4):
            self.mask = np.zeros((h // 4, w // 4), np.uint8)
            pts = (self.g.desk * [w // 4, h // 4]).astype(np.int32)
            cv2.fillPoly(self.mask, [pts], 255)
        g = cv2.cvtColor(cv2.resize(frame, (w // 4, h // 4), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY)  # fmt: skip
        return cv2.GaussianBlur(g, (5, 5), 0)

    def _surface(self, frame: np.ndarray, hands_on: bool, ts: float) -> DeskEvent | None:
        cfg = self.cfg
        if hands_on:
            self.had_hands = True
            self.hands_left_at = None
            return None
        if not self.had_hands:
            self.before = self._desk_gray(frame)  # qo'lsiz holat yangilanib turadi
            return None
        if self.hands_left_at is None:
            self.hands_left_at = ts
            return None
        if ts - self.hands_left_at < cfg.take_settle_s:
            return None
        self.had_hands = False
        after = self._desk_gray(frame)
        before, self.before = self.before, after
        if before is None or before.shape != after.shape:
            return None
        diff = (cv2.absdiff(before, after) > cfg.take_diff).astype(np.uint8) & (self.mask > 0)
        diff = cv2.morphologyEx(diff, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        area = float(diff.sum()) / max(float((self.mask > 0).sum()), 1.0)
        if area < cfg.take_min_area:
            return None
        e_before = float((cv2.Canny(before, 40, 120) > 0)[diff > 0].mean())
        e_after = float((cv2.Canny(after, 40, 120) > 0)[diff > 0].mean())
        if e_before == e_after:
            return None
        kind = "desk_take" if e_before > e_after else "desk_put"  # qirralar ko'paysa qo'yildi
        ys, xs = np.nonzero(diff)
        c = np.array([xs.mean() / diff.shape[1], ys.mean() / diff.shape[0]])
        # kim oldi: o'zgargan joyga oxirgi 3 s ichida eng yaqin bo'lgan qo'l
        cands = [(np.linalg.norm(pt - c), tid) for tid, (t, pt) in self.last_hand_at.items()
                 if ts - t < 3.0]  # fmt: skip
        owner = min(cands)[1] if cands else None
        if owner is None:
            return None
        role = self.roles.get(owner)
        info = self._pinfo(owner, role)
        if role == "cashier" or info["staff"]:
            return None  # kassir harakati kuzatilmaydi
        conf = float(np.clip(0.4 + area * 20 + abs(e_before - e_after), 0.3, 0.9))
        return DeskEvent(kind, self.hands_left_at - 1.0, ts, [info], round(conf, 3),
                         {"area": round(area, 4), "at": [round(float(c[0]), 3),
                                                         round(float(c[1]), 3)]})  # fmt: skip


def fuse(events: dict[str, list[DeskEvent]], window_s: float = 1.0
         ) -> list[tuple[DeskEvent, list[str], bool]]:  # fmt: skip
    """Ikki kassa kamerasi hodisalarini birlashtirish: bir xil tur, vaqti `window_s` ichida.
    Qaytaradi: (hodisa, kameralar, noaniq). Egalari (rollar) kelishmasa noaniq."""
    flat = sorted(((e, cam) for cam, es in events.items() for e in es), key=lambda x: x[0].start)
    out: list[tuple[DeskEvent, list[str], bool]] = []
    for e, cam in flat:
        for i, (f, cams, amb) in enumerate(out):
            if f.kind == e.kind and abs(f.start - e.start) <= window_s and cam not in cams:
                ra = sorted(str(p["role"]) for p in f.persons)
                rb = sorted(str(p["role"]) for p in e.persons)
                main = e if e.confidence > f.confidence else f
                main.confidence = round(min(0.98, max(f.confidence, e.confidence) + 0.1), 3)
                out[i] = (main, [*cams, cam], amb or (ra != rb and "None" not in ra + rb))
                break
        else:
            out.append((e, [cam], False))
    return out
