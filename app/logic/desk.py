"""Stol hodisalari qoidalari (4-bosqich, o'qitilgan modelsiz). Kadrga nisbiy koordinatalarda.

- Qo'l egasi (T4.1): tana nuqtalari bitta odamga tegishli (RTMPose har odam uchun alohida);
  bilak -> tirsak -> yelka zanjiri tekshiriladi (uzunliklar mos, tirsak ko'rinadi), aks holda
  qo'l hisobga olinmaydi. Odamning roli: sonlari (tana) kassir yoki mijoz tomonida, yoki yuz
  bo'yicha xodim. Qo'l stolga qaysi tomondan kirgani stol o'rta chizig'iga nisbatan.
- Qo'l kontakti (T4.3): ikki odamning qo'llari stol ustida (zona biroz kengaytirilgan) yelka
  enining `contact_ratio` qismidan yaqin, `contact_min_s` davomida -> hodisa. Hodisa qo'llar
  ajralgandan keyin (yoki `contact_max_s` dan so'ng) yoziladi: davomiyligi to'liq bo'ladi va
  2-bosqich (qo'l berib so'rashishmi, pulmi) butun uchrashuvni ko'radi.
- Kassir tomoniga o'tish (T4.4): mijoz qo'li stol o'rta chizig'idan kassir tomoniga o'tsa
  (kamida `cross_margin` va kassir yarmining `cross_ratio` qismi) yoki mijoz tanasi kassir tomoni
  zonasiga kirsa -> yuqori darajali hodisa. Qo'l tortilgandan keyin yoziladi; shu orada kassir
  qo'li bilan kontakt bo'lgan bo'lsa (qo'l berish, uzatish) o'tish yozilmaydi: u kontakt hodisasi.
- Kameraga juda yaqin odam (ramkasi kadrning `max_person_area` qismidan katta) tana nuqtalari
  ishonchsiz: qo'l qoidalariga kirmaydi, faqat stolni to'sadi.
- Stoldan olish va stolga qo'yish (T4.2): stol kataklari o'rganilgan fon bilan tuzilma bo'yicha
  solishtiriladi (`app/logic/deskwatch.py`, yorug'lik o'zgarishiga chidamli). O'zgargan joyda
  tuzilma ko'paysa "qo'yish", kamaysa "olish"; qo'yilgan joy fonga qaytsa "olish". Kim qilgani:
  o'zgarishdan oldin katak ustidagi oxirgi qo'l. Faqat roli aniq mijoz bo'lgan odam harakati
  yoziladi (ko'p vaqt kassir tomonida bo'lgan trek mijoz hisoblanmaydi); kassir qo'ygan narsani
  mijoz olsa `passed_from = cashier`. Mijoz tanasi (ramkasi) ustida turgan kataklar u ketmaguncha
  hal qilinmaydi: o'tib ketayotgan odam tanasi narsa emas."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from app.logic.deskwatch import DIR_MIN, DeskCells, DeskWatch, hand_tips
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
    contact_max_s: float = Field(default=5.0, ge=0.5, le=30)  # uzoq uchrashuv shunda yoziladi
    contact_gap_s: float = Field(default=0.5, ge=0.1, le=3)  # shuncha ajralsa uchrashuv tugadi
    cross_margin: float = Field(default=0.04, ge=0, le=0.5)  # kadr ulushi
    cross_ratio: float = Field(default=0.5, ge=0, le=1)  # kassir yarmining shuncha qismi
    cross_min_s: float = Field(default=0.4, ge=0, le=5)
    cross_hold_s: float = Field(default=3.0, ge=0.5, le=30)
    # tana bo'yicha o'tish: pol xaritasida stol chetidan kassir tomoniga kamida shuncha metr
    body_edge_m: float = Field(default=0.0, ge=-1, le=2)  # qo'l tortilmasa shunda yoziladi
    contact_pad_s: float = Field(default=1.0, ge=0, le=5)  # o'tish va kontakt orasidagi oraliq
    customer_min_s: float = Field(default=1.0, ge=0, le=10)  # mijoz deb tanish uchun
    max_person_area: float = Field(default=0.35, gt=0, le=1)  # kadr ulushi
    take_settle_s: float = Field(default=1.0, ge=0, le=5)  # o'zgarish shuncha turg'un tursin
    take_min_cells: int = Field(default=2, ge=1, le=50)  # kamida shuncha katak o'zgarsin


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

    def cashier_share(self, p: np.ndarray) -> float:
        """Nuqta stolning kassir yarmida qayerda: 0 o'rtada, 1 kassir chetida (perspektiva
        hisobga olinadi: chet shu nuqtadan o'rta chiziqqa tik yo'nalishda qidiriladi)."""
        if self.divider is None:
            return 0.0
        depth = self.cashier_depth(p)
        if depth <= 0:
            return 0.0
        d = self.divider[1] - self.divider[0]
        n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
        if self.cashier_depth(p + n * 1e-3) < depth:
            n = -n  # kassir tomoniga qaragan normal
        edge = _ray_exit(p, n, self.desk)
        if edge is None:
            return 1.0  # stoldan tashqarida (kengaytirilgan zonada)
        return float(depth / (depth + edge))


def _ray_exit(p: np.ndarray, n: np.ndarray, poly: np.ndarray) -> float | None:
    """`p` dan `n` yo'nalishidagi nur ko'pburchak chegarasini qancha masofada kesadi."""
    best = None
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        e = b - a
        den = n[0] * (-e[1]) - n[1] * (-e[0])
        if abs(den) < 1e-12:
            continue
        r = a - p
        t = (r[0] * (-e[1]) - r[1] * (-e[0])) / den
        u = (n[0] * r[1] - n[1] * r[0]) / den
        if t > 1e-9 and -1e-9 <= u <= 1 + 1e-9 and (best is None or t < best):
            best = float(t)
    return best


# --- odamlar va qo'llar ----------------------------------------------------------------


@dataclass
class Person:
    track_id: int
    kps: np.ndarray  # (17, 3) kadrga nisbiy x, y + ishonch
    box: np.ndarray  # (4,) kadrga nisbiy
    staff: bool = False  # yuz bo'yicha kassir/xodim
    person_id: int | None = None
    session_id: int | None = None  # bazadagi sessiya (hali yaratilmagan bo'lsa None)
    sid: int | None = None  # xotiradagi tashrif (`SessionManager`)
    floor_side: str | None = None  # pol xaritasi bo'yicha stolning qaysi tomonida
    floor_edge: float | None = None  # o'sha tomonda stol chetidan masofa, m (manfiy: stol ustida)
    floored: bool = False  # pol xaritasida joyi ma'lum (stoldan uzoq bo'lsa ham)


def person_role(p: Person, g: DeskGeometry, thr: float) -> str | None:
    """ "cashier" | "customer" | None.

    Xodim (yuz yoki u orqali ism) har doim kassir: stoldan chiqib mijoz tomonida yursa ham
    uning harakati mijoz hodisasi emas. Keyin pol xaritasidagi joy (barcha kameralarda bir
    xil), u bo'lmasa kadrdagi tana (son yoki yelka o'rtasi) qaysi zona yoki tomonda."""
    if p.staff:
        return "cashier"
    if p.floor_side in ("cashier", "customer"):
        return p.floor_side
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
    share: float = 0.0  # kassir yarmining qancha qismiga yetgan (0..1)


@dataclass
class DeskEvent:
    kind: str  # hand_contact | desk_cross | desk_take
    start: float
    end: float
    persons: list[dict[str, Any]]  # [{track_id, role, person_id, session_id, sid}]
    confidence: float
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class _Contact:
    since: float
    last: float
    min_dist: float
    roles: dict[int, str | None] = field(default_factory=dict)
    qualified: bool = False  # `contact_min_s` dan uzoq davom etdi
    reported: bool = False


@dataclass
class _Cross:
    since: float
    last: float
    depth: float = 0.0
    share: float = 0.0
    body: bool = False  # tanasi kassir tomonida
    body_by: str | None = None  # "floor" (pol xaritasi) yoki "frame" (kadrdagi son/yelka)
    reported: bool = False
    reach: np.ndarray | None = None  # qo'l eng chuqur yetgan nuqta (2-bosqich shu joyni ko'radi)


class DeskTracker:
    """Bitta kassa kamerasi uchun holat va qoidalar."""

    def __init__(self, camera_id: str, geom: DeskGeometry, cfg: DeskSettings | None = None):
        self.camera_id = camera_id
        self.g = geom
        self.cfg = cfg or DeskSettings()
        self.desk_x = expand(geom.desk, self.cfg.desk_expand)
        self.contacts: dict[tuple[int, int], _Contact] = {}
        self.cooldown: dict[tuple[int, int], float] = {}
        self.cross: dict[int, _Cross] = {}
        self.contact_spans: dict[int, list[tuple[float, float]]] = {}  # trek -> kontakt vaqtlari
        # trek -> mijoz tomonidan qo'l uzatgan vaqt (birinchi, oxirgi)
        self.customer_at: dict[int, tuple[float, float]] = {}
        self.first_seen: dict[int, float] = {}
        self.bodies: dict[int, tuple[float, np.ndarray]] = {}  # stolni to'suvchi: (vaqt, ramka)
        self.last_hand_at: dict[int, tuple[float, np.ndarray]] = {}  # track -> (vaqt, nuqta)
        self.cells: DeskCells | None = None  # stol kataklari (fon bilan solishtirish)
        self.persons: dict[int, Person] = {}
        self.roles: dict[int, str | None] = {}  # trekning oxirgi ma'lum roli
        self.votes: dict[int, list[int]] = {}  # trek -> [kassir deb ko'rilgan, roli ma'lum kadr]
        self.known: dict[int, Person] = {}  # oxirgi ko'rilgan holati (stoldan ketgan bo'lsa ham)
        self.seen_at: dict[int, float] = {}
        # ishdan tashqari vaqt: kassir/xodim qilgan stol o'zgarishlari ham yoziladi
        self.record_all = False

    # --- qo'llar ------------------------------------------------------------------

    def hands(self, people: list[Person]) -> list[Hand]:
        thr = self.cfg.kp_thr
        out = []
        for p in people:
            if self.too_close(p):
                continue
            role = person_role(p, self.g, thr) or self.roles.get(p.track_id)
            self.roles[p.track_id] = role
            sw = shoulder_width(p.kps, thr) or float(p.box[2] - p.box[0]) * 0.4
            for arm, side in zip(ARMS, "LR", strict=True):
                if not arm_ok(p.kps, arm, thr):
                    continue
                wr = p.kps[arm[2], :2]
                out.append(Hand(p.track_id, side, wr, role, point_in_poly(wr, self.desk_x),
                                self.g.cashier_depth(wr), sw,
                                self.g.cashier_share(wr)))  # fmt: skip
        return out

    def too_close(self, p: Person) -> bool:
        """Kameraga juda yaqin: tana nuqtalari ishonchsiz (kadrdan chiqib ketadi)."""
        b = p.box
        return float((b[2] - b[0]) * (b[3] - b[1])) > self.cfg.max_person_area

    def is_customer(self, tid: int) -> bool:
        """Trek kamida `customer_min_s` mijoz tomonidan qo'l uzatgan."""
        span = self.customer_at.get(tid)
        return span is not None and span[1] - span[0] >= self.cfg.customer_min_s

    def mostly_cashier(self, tid: int) -> bool:
        """Trek roli ma'lum kadrlarning kamida yarmida kassir tomonida bo'lgan."""
        cashier, total = self.votes.get(tid, (0, 0))
        return total > 0 and cashier * 2 >= total

    def is_cashier_track(self, tid: int) -> bool:
        """Trek kassir/xodimmi (hodisa chiqqandan keyingi eng yangi holat bo'yicha): yuz yoki
        tana bo'yicha xodim qulflangan (`Person.staff`), yoki roli ma'lum kadrlarning ko'pi
        kassir tomonida. Mijoz tomonga qo'l uzatgan trek (`is_customer`) kassir emas."""
        p = self.persons.get(tid) or self.known.get(tid)
        if p is not None and p.staff:
            return True
        return self.mostly_cashier(tid) and not self.is_customer(tid)

    def _contact_near(self, tid: int, start: float, end: float) -> bool:
        pad = self.cfg.contact_pad_s
        return any(a - pad <= end and start <= b + pad for a, b in self.contact_spans.get(tid, []))

    def _pinfo(self, tid: int, role: str | None) -> dict[str, Any]:
        p = self.persons.get(tid) or self.known.get(tid)
        return {
            "track_id": tid, "role": role, "person_id": p.person_id if p else None,
            "session_id": p.session_id if p else None, "staff": bool(p and p.staff),
            "sid": p.sid if p else None,
        }  # fmt: skip

    # --- har kadr -----------------------------------------------------------------

    def update(self, people: list[Person], ts: float, frame: np.ndarray | None = None
               ) -> list[DeskEvent]:  # fmt: skip
        self.persons = {p.track_id: p for p in people}
        self.known.update(self.persons)
        for tid in self.persons:
            self.seen_at[tid] = ts
            self.first_seen.setdefault(tid, ts)
        for tid in [t for t, x in self.seen_at.items() if ts - x > 60]:  # eskilarini unutish
            for d in (self.seen_at, self.known, self.roles, self.last_hand_at, self.first_seen,
                      self.customer_at, self.contact_spans, self.votes):  # fmt: skip
                d.pop(tid, None)
        hs = self.hands(people)
        for p in people:
            if self.too_close(p):
                continue
            role = person_role(p, self.g, self.cfg.kp_thr)
            if role is not None:
                v = self.votes.setdefault(p.track_id, [0, 0])
                v[0] += role == "cashier"
                v[1] += 1
        out: list[DeskEvent] = []
        for h in hs:
            if h.on_desk:
                self.last_hand_at[h.track_id] = (ts, h.pt)
        out += self._contacts(hs, ts)
        out += self._crossing(people, hs, ts)
        if frame is not None:
            out += self._surface(frame, people, ts)
        return out

    def _contacts(self, hs: list[Hand], ts: float) -> list[DeskEvent]:
        cfg = self.cfg
        out = []
        seen = set()
        on = [h for h in hs if h.on_desk or h.role is not None]
        for i, a in enumerate(on):
            for b in on[i + 1 :]:
                if a.track_id == b.track_id:
                    continue
                # qo'ldan qo'lga uzatishda bitta qo'l (ko'pincha kassirniki, stolning ichki
                # tomonida) poligondan tashqarida bo'ladi: ikkinchisi stolda, rollari har xil
                # bo'lsa va qo'llar yetarlicha yaqin bo'lsa kontakt (masofa quyida tekshiriladi)
                if not (a.on_desk and b.on_desk) and (
                        not (a.on_desk or b.on_desk) or a.role == b.role):  # fmt: skip
                    continue
                key = tuple(sorted((a.track_id, b.track_id)))
                d = float(np.linalg.norm(a.pt - b.pt)) / max((a.scale + b.scale) / 2, 1e-4)
                if d > cfg.contact_ratio or key in seen:
                    continue
                seen.add(key)
                c = self.contacts.get(key)
                if c is None:
                    c = self.contacts[key] = _Contact(ts, ts, d)
                c.last, c.min_dist = ts, min(c.min_dist, d)
                c.roles.update({a.track_id: a.role, b.track_id: b.role})
                for tid in key:  # o'tish qoidasi uchun: shu payt qo'l kontaktda edi
                    spans = self.contact_spans.setdefault(tid, [])
                    if spans and spans[-1][1] >= c.since:
                        spans[-1] = (spans[-1][0], ts)
                    else:
                        spans.append((c.since, ts))
                    del spans[:-10]
                cooled = ts - self.cooldown.get(key, -1e9) >= cfg.contact_cooldown_s
                if not c.qualified and ts - c.since >= cfg.contact_min_s and cooled:
                    c.qualified = True
                if c.qualified and not c.reported and ts - c.since >= cfg.contact_max_s:
                    out.append(self._contact_event(key, c, ts))
        for key in [k for k, c in self.contacts.items()
                    if k not in seen and ts - c.last > cfg.contact_gap_s]:  # fmt: skip
            c = self.contacts.pop(key)
            if c.qualified and not c.reported:
                out.append(self._contact_event(key, c, c.last))
        return out

    def _contact_event(self, key: tuple[int, int], c: _Contact, end: float) -> DeskEvent:
        cfg = self.cfg
        c.reported = True
        self.cooldown[key] = end
        roles = {t: c.roles.get(t) for t in key}
        conf = float(np.clip(1.2 - c.min_dist / cfg.contact_ratio, 0.3, 0.95))
        if roles[key[0]] == roles[key[1]]:
            conf *= 0.6  # ikkalasi bir tomonda: kassir-mijoz emas
        customer = next((t for t, r in roles.items() if r == "customer"), None)
        data = {"min_dist": round(c.min_dist, 3), "duration_s": round(end - c.since, 2)}
        if customer is not None and customer in self.first_seen:
            # kelganiga necha soniya bo'lgan: salomlashish odatda kelgan zahoti bo'ladi
            data["since_arrival_s"] = round(c.since - self.first_seen[customer], 1)
        return DeskEvent("hand_contact", c.since, end,
                         [self._pinfo(t, r) for t, r in roles.items()], round(conf, 3),
                         data)  # fmt: skip

    def _crossing(self, people: list[Person], hs: list[Hand], ts: float) -> list[DeskEvent]:
        cfg = self.cfg
        out = []
        hand: dict[int, Hand] = {}
        for h in hs:
            if (h.role == "customer" and h.on_desk and h.depth > cfg.cross_margin
                    and h.share >= cfg.cross_ratio
                    and not self.is_cashier_track(h.track_id)
                    and (h.track_id not in hand or h.depth > hand[h.track_id].depth)):  # fmt: skip
                hand[h.track_id] = h
        body: dict[int, str] = {}
        for p in people:  # mijoz tanasi kassir tomonida
            # kameraga juda yaqin: faqat yuzidan tanilgan begona (aks holda kassir bo'lishi mumkin)
            near = self.too_close(p) and p.person_id is None
            if (self.g.cashier_side is None or p.staff or near
                    or not self.is_customer(p.track_id)):  # fmt: skip
                continue
            if p.floored:
                # pol xaritasi bor: faqat stol chetidan o'tib kassir tomonida turgani. Kadrdagi
                # son/yelka stolga suyangan mijozda istiqbol tufayli kassir tomoniga tushadi.
                if p.floor_side == "cashier" and (p.floor_edge or 0.0) >= cfg.body_edge_m:
                    body[p.track_id] = "floor"
            elif person_role(p, self.g, cfg.kp_thr) == "cashier":
                body[p.track_id] = "frame"
        for tid in set(hand) | set(body):
            c = self.cross.get(tid)
            if c is None:
                c = self.cross[tid] = _Cross(ts, ts)
            c.last = ts
            if tid in body:
                c.body, c.body_by = True, c.body_by or body[tid]
            if tid in hand:
                if hand[tid].depth >= c.depth:
                    c.reach = hand[tid].pt.copy()
                c.depth = max(c.depth, hand[tid].depth)
                c.share = max(c.share, hand[tid].share)
            if not c.reported and ts - c.since >= cfg.cross_hold_s:
                out += self._cross_event(tid, c, ts)
        for tid in [t for t, c in self.cross.items() if ts - c.last > 0.3]:
            c = self.cross.pop(tid)
            if not c.reported:
                out += self._cross_event(tid, c, c.last)
        # mijoz deb ko'rilgan treklar (keyin kassir tomoniga o'tsa ham mijoz)
        for h in hs:
            if h.role == "customer":
                first = self.customer_at.get(h.track_id, (ts, ts))[0]
                self.customer_at[h.track_id] = (first, ts)
        return out

    def _cross_event(self, tid: int, c: _Cross, end: float) -> list[DeskEvent]:
        c.reported = True
        if end - c.since < self.cfg.cross_min_s:
            return []
        if self.is_cashier_track(tid):
            return []  # kassirning o'zi stol chegarasidan o'tishi: hodisa emas
        if self._contact_near(tid, c.since, end):
            return []  # qo'l berish yoki uzatish: kontakt hodisasi o'zi yoziladi
        data = {"depth": round(c.depth, 3), "share": round(c.share, 2),
                "duration_s": round(end - c.since, 2)}  # fmt: skip
        if c.body:
            data["body"] = True
            data["body_by"] = c.body_by
        if c.reach is not None:
            data["reach"] = [round(float(v), 3) for v in c.reach]
        return [DeskEvent("desk_cross", c.since, end, [self._pinfo(tid, "customer")], 0.8, data)]

    def _surface(self, frame: np.ndarray, people: list[Person], ts: float) -> list[DeskEvent]:
        cfg = self.cfg
        if self.cells is None:
            self.cells = DeskCells(DeskWatch(self.g.desk))
        self.cells.settle_s, self.cells.min_cells = cfg.take_settle_s, cfg.take_min_cells
        tips = [
            (p.track_id, x)
            for p in people
            for x in (
                *hand_tips(p.kps, cfg.kp_thr),
                *(p.kps[i, :2] for i in (L_WR, R_WR) if p.kps[i, 2] >= cfg.kp_thr),
            )
        ]
        self.cells.see_hands(ts, tips)
        # kirgan odamlar tanasi (ramkasi) ostidagi kataklar u ketmaguncha hal qilinmaydi
        # (tez yurganda detektor bir-ikki kadr yo'qotadi: ramka `BODY_LINGER_S` eslab turiladi)
        for p in people:
            cashier = self.roles.get(p.track_id) == "cashier" and not self.is_customer(p.track_id)
            if not p.staff and not cashier:
                self.bodies[p.track_id] = (ts, p.box)
            else:
                self.bodies.pop(p.track_id, None)
        for tid in [t for t, (at, _b) in self.bodies.items() if ts - at > BODY_LINGER_S]:
            del self.bodies[tid]
        blockers = [b for _at, b in self.bodies.values()]
        changes = self.cells.step(ts, frame, [p.kps for p in people], self.roles, blockers)
        out = []
        n_inside = max(int(self.cells.watch.inside.sum()), 1)
        for ch in changes:
            info = self._pinfo(ch.track, ch.role)
            # faqat aniq mijoz: kassir, xodim, roli noma'lum yoki ko'p vaqt kassir tomonida
            # bo'lgan trek (bir-ikki kadrda mijoz tomonga adashib tushgan kassir) yozilmaydi.
            # Ishdan tashqari vaqtda qo'li ko'ringan har kimniki yoziladi.
            if self.record_all:
                if ch.track is None:
                    continue
            elif ch.role != "customer" or info["staff"] or self.mostly_cashier(ch.track):
                continue
            at, box = self.cells.where(ch.cells)
            area = len(ch.cells) / n_inside
            conf = float(np.clip(0.45 + 0.05 * len(ch.cells), 0.45, 0.9))
            data = {"area": round(area, 4), "at": at, "box": box, "cells": len(ch.cells)}
            if ch.passed_from:
                data["passed_from"] = ch.passed_from
            if ch.direction is not None:
                data["direction"] = ch.direction
                if abs(ch.direction) < DIR_MIN:
                    data["direction_uncertain"] = True
            out.append(DeskEvent(ch.kind, ch.start, ch.end, [info], round(conf, 3), data))
        return out


# Ikki kamera ko'rinishlarini birlashtirish va tekshirish (cv_grok `kassa/candidates.py` dan):
FUSE_S = 1.0  # bir hodisaning ikki kameradagi boshi yoki oxiri shuncha yaqin (s)
CONFIRM_WAIT_S = 4.0  # ikkinchi kamera shuncha kutiladi, keyin hodisa bitta kamera bilan yoziladi
VETO_PAD_S = 1.0  # bitta kamera ko'rgan qo'l kontakti: ikkinchi kamera shu oraliqda tekshiriladi
VETO_MIN_FRAMES = 5  # ikkinchi kamera ikki odam qo'lini kamida shuncha kadrda ko'rgan bo'lsin
VETO_RATIO = 1.0  # va qo'llar hech qachon yelka enining shu qismidan yaqinlashmagan bo'lsa: burchak


BODY_LINGER_S = 1.0  # odam ramkasi ko'rinmay qolgandan keyin ham shuncha stolni to'sadi
MERGE_S = 2.0  # bir kamerada bir odamning bir turdagi hodisalari shuncha yaqin bo'lsa bitta


# Mijoz sessiyasini ochadigan hodisalar: kassir bilan qo'l kontakti (pul/narsa uzatish, qo'l berish)
# va kassirdan boshqa odam stoldan narsa olgani yoki stolga narsa qo'ygani. Oddiy o'tish sessiya
# ochmaydi (bor sessiyaga yoziladi); kassir tomoniga o'tish faqat u yerdan narsa olingani
# ko'ringanda ochadi.
CONTACT_KINDS = ("hand_contact", "money_transfer", "handshake", "item_transfer")


def _cashier_side(p: dict[str, Any]) -> bool:
    return bool(p.get("staff")) or p.get("role") == "cashier"


def with_cashier(persons: list[dict[str, Any]]) -> bool:
    """Kassir va mijoz (kassir bo'lmagan begona) orasidagi uchrashuv. Ikki kassir yoki ikki
    mijoz orasidagisi emas: bu kassirning (yoki mijozlarning) o'z harakati."""
    return any(_cashier_side(p) for p in persons) and any(not _cashier_side(p) for p in persons)


def session_customers(kind: str, persons: list[dict[str, Any]],
                      stage2: dict[str, Any] | None = None) -> list[dict[str, Any]]:  # fmt: skip
    """Tasdiqlangan hodisada sessiyasi ochiladigan mijozlar (bo'sh: hodisa sessiya ochmaydi).
    `kind` 2-bosqichdan keyingi tur."""
    stage2 = stage2 or {}
    if kind in CONTACT_KINDS:
        if not with_cashier(persons):
            return []
    elif kind == "desk_cross":
        if not stage2.get("item_taken"):
            return []
    elif kind not in ("desk_take", "desk_put"):
        return []
    out = [p for p in persons if not _cashier_side(p) and p.get("sid") is not None]
    sure = [p for p in out if p.get("role") == "customer"]
    return sure or out


def _owner(e: DeskEvent) -> int | None:
    p = next((p for p in e.persons if p.get("role") == "customer"), None)
    p = p or (e.persons[0] if e.persons else None)
    return p.get("track_id") if p else None


def merge_into(pending: list[DeskEvent], ev: DeskEvent, gap_s: float = MERGE_S) -> bool:
    """Bir kameraning bo'lak-bo'lak chiqqan hodisasi (masalan bitta narsa uchun bir necha
    katak guruhi) oldingisiga qo'shiladi. Qo'shilsa True."""
    for e in pending:
        if (e.kind != ev.kind or _owner(e) != _owner(ev)
                or ev.start > e.end + gap_s or e.start > ev.end + gap_s):  # fmt: skip
            continue
        e.start, e.end = min(e.start, ev.start), max(e.end, ev.end)
        e.confidence = max(e.confidence, ev.confidence)
        d, x = e.data, ev.data
        if "cells" in d and "cells" in x:
            if x["cells"] > d["cells"]:
                d["at"] = x.get("at", d.get("at"))
            if "direction" in d or "direction" in x:  # kataklar soni bo'yicha o'rtacha
                da, xa = d.get("direction"), x.get("direction")
                if da is None or xa is None:
                    d["direction"] = da if xa is None else xa
                else:
                    d["direction"] = round((da * d["cells"] + xa * x["cells"])
                                           / (d["cells"] + x["cells"]), 3)  # fmt: skip
                d.pop("direction_uncertain", None)
                if d["direction"] is not None and abs(d["direction"]) < DIR_MIN:
                    d["direction_uncertain"] = True
            d["cells"] = d["cells"] + x["cells"]
            d["area"] = round(d.get("area", 0) + x.get("area", 0), 4)
            if d.get("box") and x.get("box"):
                a, b = d["box"], x["box"]
                d["box"] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
            e.confidence = round(float(np.clip(0.45 + 0.05 * d["cells"], 0.45, 0.9)), 3)
        for k in ("depth", "share", "duration_s", "min_dist"):
            if k in x:
                d[k] = (min if k == "min_dist" else max)(d.get(k, x[k]), x[k])
        if x.get("passed_from"):
            d["passed_from"] = x["passed_from"]
        d["merged"] = d.get("merged", 1) + 1
        return True
    return False


CHANGE_KINDS = ("desk_take", "desk_put")


def _family(kind: str) -> str:
    return "desk_change" if kind in CHANGE_KINDS else kind


def same_moment(a: DeskEvent, b: DeskEvent, window_s: float = FUSE_S) -> bool:
    """Bir hodisaning ikki kameradagi ko'rinishi: tur bir xil (olish va qo'yish bitta oila:
    kameralar yo'nalishda kelishmasligi mumkin), boshi yoki oxiri yaqin."""
    return _family(a.kind) == _family(b.kind) and (
        abs(a.start - b.start) <= window_s or abs(a.end - b.end) <= window_s
    )


def _arbitrate(group: list[tuple[DeskEvent, str]], main: DeskEvent) -> None:
    """Ikki kamera stoldagi o'zgarish yo'nalishida kelishmasa: yo'nalish bahosi kataklar soni
    bilan tortilgan yig'indisi hal qiladi; kichik bo'lsa yo'nalish noaniq."""
    kinds = {e.kind for e, _ in group}
    if len(kinds) < 2 or not kinds <= set(CHANGE_KINDS):
        return
    total = weight = 0.0
    for e, _ in group:
        d = e.data.get("direction")
        if d is None:  # fonga qaytish bo'yicha aniqlangan yo'nalish: kuchli dalil
            d = 1.0 if e.kind == "desk_put" else -1.0
        n = e.data.get("cells", 1)
        total, weight = total + d * n, weight + n
    score = total / max(weight, 1.0)
    main.kind = "desk_put" if score >= 0 else "desk_take"
    main.data["direction"] = round(score, 3)
    main.data["direction_views"] = sorted(e.kind for e, _ in group)
    if abs(score) < DIR_MIN:
        main.data["direction_uncertain"] = True
    else:
        main.data.pop("direction_uncertain", None)


def group_views(flat: list[tuple[DeskEvent, str]], window_s: float = FUSE_S
                ) -> list[list[tuple[DeskEvent, str]]]:  # fmt: skip
    """(hodisa, kamera) lar guruhlari: har guruhda har kameradan ko'pi bilan bitta ko'rinish."""
    groups: list[list[tuple[DeskEvent, str]]] = []
    for e, cam in sorted(flat, key=lambda x: x[0].start):
        for g in groups:
            if cam not in {c for _, c in g} and any(same_moment(f, e, window_s) for f, _ in g):
                g.append((e, cam))
                break
        else:
            groups.append([(e, cam)])
    return groups


def combine(group: list[tuple[DeskEvent, str]], prefer: tuple[str, ...] = ()
            ) -> tuple[DeskEvent, list[str], bool]:  # fmt: skip
    """Guruhdan bitta hodisa: asosiy kamera `prefer` dagi (mijoz yuzi ko'rinadigan) kamera, u
    bo'lmasa ishonchi yuqorisi; ikkinchi kamera ishonchni oshiradi. Egalari (rollar)
    kelishmasa noaniq."""
    top = max(e.confidence for e, _ in group)
    pool = [e for e, c in group if c in prefer] or [e for e, _ in group]
    main = max(pool, key=lambda e: e.confidence)
    main.confidence = top
    # asosiy hodisa kamerasi birinchi: rasm, kontur va katak joyi shu kameraniki
    cams = sorted((c for _, c in group), key=lambda c: c != next(x for e, x in group if e is main))
    main.data["camera"] = cams[0]
    roles = [sorted(str(p["role"]) for p in e.persons) for e, _ in group]
    known = [r for r in roles if "None" not in r]
    amb = any(r != known[0] for r in known[1:]) if known else False
    if len(group) > 1:
        main.confidence = round(min(0.98, top + 0.1 * (len(group) - 1)), 3)
        _arbitrate(group, main)
    return main, cams, amb


def _wrists(kps: np.ndarray, thr: float) -> list[np.ndarray]:
    return [kps[i, :2] for i in (9, 10) if kps[i, 2] >= thr]


def angle_only(frames: list[tuple[float, dict]], start: float, end: float, thr: float = 0.35,
               pad_s: float = VETO_PAD_S, min_frames: int = VETO_MIN_FRAMES,
               ratio: float = VETO_RATIO) -> bool:  # fmt: skip
    """Bitta kamera ko'rgan qo'l kontakti burchak aldovimi: ikkinchi kamera o'sha paytda mijoz va
    boshqa odamning qo'llarini yetarli kadrda ko'rgan-u, ular hech yaqinlashmagan.
    `frames`: (vaqt, {"people": [(trek, rol, nuqtalar (17,3) kadrga nisbiy)]}). Ikkinchi kamera
    ko'rmagan bo'lsa (kadr kam) False: hodisa qoladi."""
    seen, closest = 0, float("inf")
    for ts, info in frames:
        if not start - pad_s <= ts <= end + pad_s:
            continue
        people = info.get("people") or []
        customers = [k for _t, role, k in people if role == "customer"]
        others = [k for _t, role, k in people if role != "customer"]
        best = float("inf")
        for a in customers:
            for b in others:
                wa, wb = _wrists(a, thr), _wrists(b, thr)
                if not wa or not wb:
                    continue
                scale = min(shoulder_width(a, thr), shoulder_width(b, thr)) or 0.05
                d = min(float(np.linalg.norm(x - y)) for x in wa for y in wb)
                best = min(best, d / scale)
        if best < float("inf"):
            seen += 1
            closest = min(closest, best)
    return seen >= min_frames and closest > ratio


def fuse(events: dict[str, list[DeskEvent]], window_s: float = FUSE_S
         ) -> list[tuple[DeskEvent, list[str], bool]]:  # fmt: skip
    """Ikki kassa kamerasi hodisalarini birlashtirish (`group_views` va `combine`).
    Qaytaradi: (hodisa, kameralar, noaniq)."""
    flat = [(e, cam) for cam, es in events.items() for e in es]
    return [combine(g) for g in group_views(flat, window_s)]
