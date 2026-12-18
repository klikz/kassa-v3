"""Kamera salomatligi: uzilish, to'silish, kadr qotishi, surilish.

Har kamera uchun holat mashinasi; har muammo `trigger_s` davomida uzluksiz bo'lsa hodisa
boshlanadi, `clear_s` davomida yo'qolsa tugaydi (bir lahzalik shovqin hodisa bermaydi).

- Uzilish: manba ulanmagan yoki `offline_s` dan beri yangi kadr yo'q.
- Qotish: kadrlar kelyapti, lekin tasvir aynan bir xil. Bo'sh xonaning tungi IR yozuvida ham
  kadrlar farqi 0.04-0.09 (sensor shovqini), qotgan oqimda esa aynan 0; chegara 0.01.
- To'silish: tasvir bir tekis (yorqinlik dispersiyasi va qirralar zichligi juda past) yoki
  qirralar zichligi odatdagidan keskin tushgan (lens yopilgan, oldiga narsa qo'yilgan).
- Surilish: tayanch kadr bilan ORB nuqtalari solishtiriladi; tayanch nuqtalari o'rtacha
  `move_frac` dan ko'p siljigan bo'lsa (kadr eniga nisbatan) kalibrovka buzilgan. Yolg'on
  signalga qarshi:
  * tayanch kadr bir necha kadrning medianasi (o'tib ketayotgan odamlar o'chadi), kunduzgi va
    tungi IR rejim uchun alohida (IR tasvir kunduzgisiga mos kelmaydi);
  * odam to'rtburchaklari ORB niqobidan chiqariladi, odamlar kadrni ko'p to'sganda o'lchanmaydi;
  * faqat siljish+burilish+masshtab (`estimateAffinePartial2D`), mos nuqtalar soni va ulushi
    yetarli bo'lishi, masshtab ~1 va siljish `move_max_frac` dan kichik bo'lishi shart
    (aks holda o'lchov tashlanadi - kadr enidan katta "siljish" jismonan bo'lmaydi);
  * histerezis: `move_frac` dan oshsa boshlanadi, `move_clear_frac` dan tushsa tugaydi;
    `moved_s` (5 daq) davomida har o'lchov chegaradan oshgan bo'lishi kerak.

E'tiborsiz joylar (ekran, oyna aksi; `ignorezones.py`) hech bir tekshiruvda hisobga olinmaydi:
ekrandagi harakat kadr qotmaganini ko'rsatmaydi, surilish nuqtalari u yerdan olinmaydi.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, Field

SETTINGS_KEY = "camera_health"
KINDS = ("camera_offline", "camera_frozen", "camera_blocked", "camera_moved")


class HealthSettings(BaseModel):
    offline_s: float = Field(default=10, ge=1, le=600)
    frozen_s: float = Field(default=15, ge=2, le=600)
    blocked_s: float = Field(default=5, ge=1, le=600)
    moved_s: float = Field(default=300, ge=1, le=7200)
    clear_s: float = Field(default=10, ge=1, le=600)
    moved_clear_s: float = Field(default=60, ge=1, le=3600)
    frozen_diff: float = Field(default=0.01, ge=0, le=5)  # o'rtacha piksel farqi (0..255)
    blocked_std: float = Field(default=6.0, ge=0, le=50)
    blocked_edge_ratio: float = Field(default=0.2, ge=0, le=1)  # odatdagidan shuncha kam
    move_frac: float = Field(default=0.02, ge=0.002, le=0.2)  # kadr enining ulushi
    move_clear_frac: float = Field(default=0.01, ge=0.001, le=0.2)  # shundan pastda: joyida
    move_max_frac: float = Field(default=0.3, ge=0.05, le=1)  # bundan kattasi xato o'lchov
    move_min_inliers: int = Field(default=40, ge=10, le=500)
    move_min_inlier_ratio: float = Field(default=0.4, ge=0.05, le=1)
    move_max_scale: float = Field(default=0.15, ge=0.01, le=1)  # |masshtab - 1| chegarasi
    move_max_person_frac: float = Field(default=0.4, ge=0, le=1)  # odamlar shundan ko'p to'ssa
    ref_frames: int = Field(default=5, ge=1, le=30)  # tayanch = shuncha kadr medianasi
    notify_cooldown_s: float = Field(default=6 * 3600, ge=0, le=7 * 86400)  # bir tur uchun
    check_every_s: float = Field(default=0.5, ge=0.1, le=10)
    move_every_s: float = Field(default=10, ge=1, le=600)


@dataclass
class FrameStats:
    small: np.ndarray  # 160 enli kulrang
    std: float
    edges: float  # qirra piksellari ulushi


def _ignored(ignore: Any, w: int, h: int, grow: int = 0) -> np.ndarray | None:
    """E'tiborsiz joylar niqobi (bool) shu o'lchamda, `grow` piksel kengaytirilgan."""
    if not ignore:
        return None
    m = ignore.mask(w, h)
    if grow:
        m = cv2.dilate(m, np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))
    return m > 0


def frame_stats(img: np.ndarray, ignore: Any = None) -> FrameStats:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    k = 160 / g.shape[1]
    small = cv2.resize(g, (160, max(round(g.shape[0] * k), 1)), interpolation=cv2.INTER_AREA)
    m = _ignored(ignore, small.shape[1], small.shape[0])
    if m is None or not m.any() or m.all():
        e = cv2.Canny(small, 50, 150)
        return FrameStats(small, float(small.std()), float((e > 0).mean()))
    small = small.copy()
    small[m] = np.uint8(small[~m].mean())  # zona bir tekis: undagi o'zgarish farq bermaydi
    e = cv2.Canny(small, 50, 150)
    md = _ignored(ignore, small.shape[1], small.shape[0], 1)
    e[md] = 0
    return FrameStats(small, float(small[~m].std()), float((e > 0).sum() / max((~md).sum(), 1)))


def mean_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def light_mode(img: np.ndarray) -> str:
    """'ir': tungi infraqizil (rangsiz) tasvir, 'day': rangli."""
    if img.ndim != 3:
        return "ir"
    small = cv2.resize(img, (64, max(round(img.shape[0] * 64 / img.shape[1]), 1)))
    sat = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 1]
    return "ir" if float(sat.mean()) < 12 else "day"


def person_cover(boxes: Any, w: int, h: int) -> float:
    """Odam to'rtburchaklari kadrning qancha ulushini egallaydi."""
    if boxes is None or len(boxes) == 0:
        return 0.0
    m = np.zeros((h, w), np.uint8)
    for x1, y1, x2, y2 in boxes:
        m[max(int(y1), 0) : max(int(y2), 0), max(int(x1), 0) : max(int(x2), 0)] = 1
    return float(m.mean())


class MotionRef:
    """Tayanch kadr bilan solishtirish (ORB + RANSAC, faqat siljish/burilish/masshtab)."""

    def __init__(self, ref: np.ndarray, width: int = 640, ignore: Any = None,
                 cfg: HealthSettings | None = None) -> None:  # fmt: skip
        self.orb = cv2.ORB_create(1000)
        self.width = width
        self.ref = ref
        self.ignore = ignore
        self.cfg = cfg or HealthSettings()
        self.ref_g = self._prep(ref)
        self.kp, self.des = self.orb.detectAndCompute(self.ref_g, self._mask(self.ref_g))

    def _mask(
        self, g: np.ndarray, boxes: Any = None, src_w: int | None = None
    ) -> np.ndarray | None:
        """ORB nuqtalari faqat e'tiborsiz joylar va odamlardan tashqarida."""
        m = _ignored(self.ignore, g.shape[1], g.shape[0], 8)
        if boxes is None or len(boxes) == 0:
            return None if m is None else np.where(m, 0, 255).astype(np.uint8)
        out = np.full(g.shape[:2], 255, np.uint8) if m is None else np.where(m, 0, 255).astype(
            np.uint8)  # fmt: skip
        k = g.shape[1] / (src_w or g.shape[1])
        for x1, y1, x2, y2 in boxes:
            px, py = (x2 - x1) * 0.1, (y2 - y1) * 0.1  # chetidan biroz kengroq
            a, b = int(max((x1 - px) * k, 0)), int(max((y1 - py) * k, 0))
            out[b : max(int((y2 + py) * k), 0), a : max(int((x2 + px) * k), 0)] = 0
        return out

    def _prep(self, img: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        k = self.width / g.shape[1]
        return cv2.resize(g, (self.width, round(g.shape[0] * k)), interpolation=cv2.INTER_AREA)

    @property
    def usable(self) -> bool:
        return self.des is not None and len(self.kp) >= 30

    def shift(self, img: np.ndarray, boxes: Any = None) -> float | None:
        """Tayanch nuqtalari o'rtacha siljishi, kadr eniga nisbatan (None: ishonchli emas)."""
        if not self.usable:
            return None
        cfg = self.cfg
        g = self._prep(img)
        kp, des = self.orb.detectAndCompute(g, self._mask(g, boxes, img.shape[1]))
        if des is None or len(kp) < 30:
            return None
        m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(self.des, des)
        if len(m) < max(20, cfg.move_min_inliers):
            return None
        src = np.float32([self.kp[x.queryIdx].pt for x in m])
        dst = np.float32([kp[x.trainIdx].pt for x in m])
        A, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                             ransacReprojThreshold=3.0)  # fmt: skip
        if A is None or inl is None:
            return None
        n = int(inl.sum())
        if n < cfg.move_min_inliers or n / len(m) < cfg.move_min_inlier_ratio:
            return None
        scale = float(np.hypot(A[0, 0], A[1, 0]))
        if abs(scale - 1) > cfg.move_max_scale:
            return None
        h, w = self.ref_g.shape
        grid = np.float32([[x, y] for x in np.linspace(0, w, 5) for y in np.linspace(0, h, 4)])
        moved = grid @ A[:, :2].T + A[:, 2]
        val = float(np.linalg.norm(moved - grid, axis=1).mean() / w)
        return None if val > cfg.move_max_frac else val


@dataclass
class Condition:
    since: float | None = None  # muammo shu vaqtdan beri kuzatilmoqda
    ok_since: float | None = None
    active_since: float | None = None  # hodisa boshlangan
    value: float = 0.0


@dataclass
class HealthChange:
    kind: str
    started: bool  # True: boshlandi, False: tugadi
    at: float
    value: float = 0.0


@dataclass
class CameraHealth:
    camera_id: str
    cfg: HealthSettings = field(default_factory=HealthSettings)
    conds: dict[str, Condition] = field(default_factory=lambda: {k: Condition() for k in KINDS})
    prev: FrameStats | None = None
    edge_base: float | None = None
    refs: dict[str, MotionRef] = field(default_factory=dict)  # rejim ('day'/'ir') -> tayanch
    ref_buf: dict[str, list[np.ndarray]] = field(default_factory=dict)  # tayanch uchun kadrlar
    on_reference: Any = None  # (kamera, rejim, kadr) - yangi tayanch hosil bo'lganda
    last_check: float = -1e9
    last_move: float = -1e9
    last_frame: float | None = None
    ignore: Any = None  # e'tiborsiz joylar (`ignorezones.IgnoreMask`)

    def set_ignore(self, ignore: Any) -> None:
        """Zonalar o'zgarsa tayanch nuqtalari ham qaytadan (zonadan tashqarida) olinadi."""
        old = [p.tolist() for p in self.ignore.polygons] if self.ignore else []
        new = [p.tolist() for p in ignore.polygons] if ignore else []
        if old == new:
            return
        self.ignore = ignore
        self.prev = None
        self.refs = {k: MotionRef(r.ref, r.width, ignore, self.cfg) for k, r in self.refs.items()}

    def _set(self, kind: str, bad: bool, now: float, trigger: float, value: float = 0.0,
             clear: float | None = None):  # fmt: skip
        c = self.conds[kind]
        c.value = value
        out = None
        if bad:
            c.ok_since = None
            c.since = c.since if c.since is not None else now
            if c.active_since is None and now - c.since >= trigger:
                c.active_since = now
                out = HealthChange(kind, True, c.since, value)
        else:
            c.since = None
            if c.active_since is not None:
                c.ok_since = c.ok_since if c.ok_since is not None else now
                if now - c.ok_since >= (self.cfg.clear_s if clear is None else clear):
                    c.active_since = None
                    c.ok_since = None
                    out = HealthChange(kind, False, now, value)
        return out

    def active(self) -> list[str]:
        return [k for k, c in self.conds.items() if c.active_since is not None]

    def tick(self, now: float, connected: bool, frame: np.ndarray | None,
             frame_ts: float | None, boxes: Any = None) -> list[HealthChange]:  # fmt: skip
        """Har siklda (kadr bo'lmasa ham) chaqiriladi. `boxes`: shu kadrdagi odamlar (xyxy)."""
        cfg = self.cfg
        out: list[HealthChange] = []
        if frame_ts is not None:
            self.last_frame = frame_ts
        stale = self.last_frame is None or now - self.last_frame > 2.0
        ch = self._set("camera_offline", not connected or stale, now, cfg.offline_s)
        if ch:
            out.append(ch)
        if frame is None or now - self.last_check < cfg.check_every_s:
            return out
        self.last_check = now
        st = frame_stats(frame, self.ignore)
        diff = mean_diff(st.small, self.prev.small) if self.prev is not None else 99.0
        self.prev = st
        for kind, bad, trig, val in (
            ("camera_frozen", diff < cfg.frozen_diff, cfg.frozen_s, diff),
            ("camera_blocked", self._blocked(st), cfg.blocked_s, st.edges),
        ):
            ch = self._set(kind, bad, now, trig, val)
            if ch:
                out.append(ch)
        if not self._blocked(st):
            # odatdagi qirralar zichligi (to'silmagan paytdagi sekin o'rtacha)
            self.edge_base = (
                st.edges if self.edge_base is None else (0.98 * self.edge_base + 0.02 * st.edges)
            )
        if now - self.last_move >= cfg.move_every_s and "camera_blocked" not in self.active():
            self.last_move = now
            ch = self._check_move(now, frame, boxes)
            if ch:
                out.append(ch)
        return out

    def _blocked(self, st: FrameStats) -> bool:
        if st.std < self.cfg.blocked_std:
            return True
        return bool(self.edge_base and st.edges < self.edge_base * self.cfg.blocked_edge_ratio)

    def _check_move(self, now: float, frame: np.ndarray, boxes: Any) -> HealthChange | None:
        cfg = self.cfg
        h, w = frame.shape[:2]
        if person_cover(boxes, w, h) > cfg.move_max_person_frac:
            return None  # odamlar fonni ko'p to'sgan: o'lchov ishonchsiz
        mode = light_mode(frame)
        ref = self.refs.get(mode)
        if ref is None or not ref.usable:
            self._collect_ref(mode, frame)
            return None
        shift = ref.shift(frame, boxes)
        if shift is None:
            return None
        c = self.conds["camera_moved"]
        limit = cfg.move_clear_frac if c.active_since is not None else cfg.move_frac
        return self._set("camera_moved", shift > limit, now, cfg.moved_s, shift,
                         clear=cfg.moved_clear_s)  # fmt: skip

    def _collect_ref(self, mode: str, frame: np.ndarray) -> None:
        """Tayanch: `ref_frames` ta kadr medianasi (o'tib ketayotgan odamlar o'chadi)."""
        buf = self.ref_buf.setdefault(mode, [])
        if buf and buf[0].shape != frame.shape:
            buf.clear()
        buf.append(frame.copy())
        if len(buf) < self.cfg.ref_frames:
            return
        img = np.median(np.stack(buf), axis=0).astype(np.uint8) if len(buf) > 1 else buf[0]
        buf.clear()
        ref = MotionRef(img, ignore=self.ignore, cfg=self.cfg)
        if not ref.usable:
            return
        self.refs[mode] = ref
        if self.on_reference is not None:
            self.on_reference(self.camera_id, mode, img)

    def set_reference(self, img: np.ndarray, mode: str | None = None) -> None:
        """Tashqi tayanch (kalibrovka kadri yoki saqlangan fayl)."""
        mode = mode or light_mode(img)
        self.refs[mode] = MotionRef(img, ignore=self.ignore, cfg=self.cfg)
        self.ref_buf.pop(mode, None)

    def reset_references(self, now: float) -> HealthChange | None:
        """Kalibrovka yangilandi: tayanch qaytadan olinadi, faol surilish hodisasi tugaydi."""
        self.refs.clear()
        self.ref_buf.clear()
        c = self.conds["camera_moved"]
        was = c.active_since is not None
        self.conds["camera_moved"] = Condition()
        return HealthChange("camera_moved", False, now, c.value) if was else None
