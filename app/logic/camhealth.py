"""Kamera salomatligi: uzilish, to'silish, kadr qotishi, surilish.

Har kamera uchun holat mashinasi; har muammo `trigger_s` davomida uzluksiz bo'lsa hodisa
boshlanadi, `clear_s` davomida yo'qolsa tugaydi (bir lahzalik shovqin hodisa bermaydi).

- Uzilish: manba ulanmagan yoki `offline_s` dan beri yangi kadr yo'q.
- Qotish: kadrlar kelyapti, lekin tasvir aynan bir xil. Bo'sh xonaning tungi IR yozuvida ham
  kadrlar farqi 0.04-0.09 (sensor shovqini), qotgan oqimda esa aynan 0; chegara 0.01.
- To'silish: tasvir bir tekis (yorqinlik dispersiyasi va qirralar zichligi juda past) yoki
  qirralar zichligi odatdagidan keskin tushgan (lens yopilgan, oldiga narsa qo'yilgan).
- Surilish: tayanch kadr (birinchi yaxshi kadr yoki kalibrovka kadri) bilan ORB nuqtalari
  solishtiriladi; tayanch nuqtalari o'rtacha `move_px` dan ko'p siljigan bo'lsa (kadr eniga
  nisbatan) kalibrovka buzilgan.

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
    moved_s: float = Field(default=30, ge=1, le=3600)
    clear_s: float = Field(default=10, ge=1, le=600)
    frozen_diff: float = Field(default=0.01, ge=0, le=5)  # o'rtacha piksel farqi (0..255)
    blocked_std: float = Field(default=6.0, ge=0, le=50)
    blocked_edge_ratio: float = Field(default=0.2, ge=0, le=1)  # odatdagidan shuncha kam
    move_frac: float = Field(default=0.02, ge=0.002, le=0.2)  # kadr enining ulushi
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


class MotionRef:
    """Tayanch kadr bilan solishtirish (ORB + RANSAC)."""

    def __init__(self, ref: np.ndarray, width: int = 640, ignore: Any = None) -> None:
        self.orb = cv2.ORB_create(1000)
        self.width = width
        self.ref = ref
        self.ignore = ignore
        self.ref_g = self._prep(ref)
        self.kp, self.des = self.orb.detectAndCompute(self.ref_g, self._mask(self.ref_g))

    def _mask(self, g: np.ndarray) -> np.ndarray | None:
        """ORB nuqtalari faqat e'tiborsiz joylardan tashqarida."""
        m = _ignored(self.ignore, g.shape[1], g.shape[0], 8)
        return None if m is None else np.where(m, 0, 255).astype(np.uint8)

    def _prep(self, img: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        k = self.width / g.shape[1]
        return cv2.resize(g, (self.width, round(g.shape[0] * k)), interpolation=cv2.INTER_AREA)

    @property
    def usable(self) -> bool:
        return self.des is not None and len(self.kp) >= 30

    def shift(self, img: np.ndarray) -> float | None:
        """Tayanch nuqtalari o'rtacha siljishi, kadr eniga nisbatan (None: aniqlab bo'lmadi)."""
        if not self.usable:
            return None
        g = self._prep(img)
        kp, des = self.orb.detectAndCompute(g, self._mask(g))
        if des is None or len(kp) < 30:
            return None
        m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(self.des, des)
        if len(m) < 20:
            return None
        src = np.float32([self.kp[x.queryIdx].pt for x in m])
        dst = np.float32([kp[x.trainIdx].pt for x in m])
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
        if H is None or inl is None or inl.sum() < 15:
            return None
        h, w = self.ref_g.shape
        grid = np.float32([[x, y] for x in np.linspace(0, w, 5) for y in np.linspace(0, h, 4)])
        moved = cv2.perspectiveTransform(grid[None], H)[0]
        return float(np.linalg.norm(moved - grid, axis=1).mean() / w)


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
    ref: MotionRef | None = None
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
        if self.ref is not None:
            self.ref = MotionRef(self.ref.ref, self.ref.width, ignore)

    def _set(self, kind: str, bad: bool, now: float, trigger: float, value: float = 0.0):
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
                if now - c.ok_since >= self.cfg.clear_s:
                    c.active_since = None
                    c.ok_since = None
                    out = HealthChange(kind, False, now, value)
        return out

    def active(self) -> list[str]:
        return [k for k, c in self.conds.items() if c.active_since is not None]

    def tick(self, now: float, connected: bool, frame: np.ndarray | None,
             frame_ts: float | None) -> list[HealthChange]:  # fmt: skip
        """Har siklda (kadr bo'lmasa ham) chaqiriladi."""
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
            if self.ref is None or not self.ref.usable:
                self.ref = MotionRef(frame, ignore=self.ignore)
            else:
                shift = self.ref.shift(frame)
                if shift is not None:
                    ch = self._set("camera_moved", shift > cfg.move_frac, now, cfg.moved_s, shift)
                    if ch:
                        out.append(ch)
        return out

    def _blocked(self, st: FrameStats) -> bool:
        if st.std < self.cfg.blocked_std:
            return True
        return bool(self.edge_base and st.edges < self.edge_base * self.cfg.blocked_edge_ratio)

    def set_reference(self, img: np.ndarray) -> None:
        self.ref = MotionRef(img, ignore=self.ignore)
