"""Pol xaritasida umumiy trek: kameralardagi treklarni chizmada bitta odamga birlashtirish.

- Har kamera treki oyoq nuqtasi homografiya orqali chizmaga (metr) o'tkaziladi; o'lchov
  noaniqligi (sigma) kameraga va oyoq ko'ringan-ko'rinmaganiga bog'liq. Kassir kamerasi mijoz
  turgan joyni yaqindan ko'radi, shuning uchun uning sigmasi eng kichik (asosiy manba).
- Umumiy trek: Kalman (x, y, vx, vy), doimiy tezlik. Har siklda har kamera kuzatuvlari
  umumiy treklarga Hungarian bilan biriktiriladi (bitta kameraning ikki kuzatuvi bitta trekka
  tushmaydi). Narx: bashorat qilingan joyga masofa (yo'nalish va tezlik bashoratda), oldingi
  bog'lanish (kamera treki shu umumiy trekka bog'langan bo'lsa chegirma), kiyim o'xshashligi
  (faqat yangi kamera treklari uchun), yuz: boshqa shaxs = taqiq, o'sha shaxs = chegirma.
- Biriktirilmagan kuzatuvlar: boshqa kameralarning yaqin turgan kuzatuvlari bilan bitta yangi
  umumiy trek ochiladi.
- Umumiy trek shaxsi yopishqoq emas: u hozir shu trekka bog'langan kamera treklarining yuz
  qarorlaridan olinadi. Yuzli kamera treki tugasa yoki boshqa umumiy trekka o'tsa shaxs ham
  ketadi (aks holda chiqib ketgan odamning umumiy trekiga bog'langan yangi odam uning ismini
  olardi).
"""

from __future__ import annotations

import itertools
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from scipy.optimize import linear_sum_assignment

SETTINGS_KEY = "fusion"
INF = 1e6


class FusionSettings(BaseModel):
    gate_m: float = Field(default=1.0, gt=0.1, le=5)  # bashoratdan shundan uzoq = boshqa odam
    bind_bonus: float = Field(default=0.4, ge=0, le=2)
    face_bonus: float = Field(default=0.3, ge=0, le=2)
    app_weight: float = Field(default=0.5, ge=0, le=2)
    merge_m: float = Field(default=0.8, gt=0, le=3)  # yangi kuzatuvlarni birlashtirish
    crowd_m: float = Field(default=1.0, ge=0, le=3)  # yaqinida boshqa odam bo'lsa
    lost_s: float = Field(default=3.0, gt=0.2, le=60)
    process_noise: float = Field(default=1.5, gt=0, le=20)  # m/s^2
    sigma: dict[str, float] = Field(
        default_factory=lambda: {"cashier": 0.25, "general": 0.4, "customer": 0.5}
    )
    estimated_foot_factor: float = Field(default=2.0, ge=1, le=5)  # oyoq ko'rinmasa
    label_min_hits: int = Field(default=5, ge=1, le=100)  # POL ismi uchun trek yoshi (sikl)


@dataclass
class Obs:
    camera_id: str
    local_id: int
    xy: np.ndarray  # chizmada, metr
    sigma: float
    person_id: int | None = None  # yuz bo'yicha
    extra: Any = None  # masalan kiyim profili
    revoked: int | None = None  # yuz qarori bekor qilingan shaxs
    waiting: bool = False  # kutish joyida


class Kalman2D:
    """Holat (x, y, vx, vy), vaqt soniyada."""

    def __init__(self, xy: np.ndarray, sigma: float) -> None:
        self.x = np.array([xy[0], xy[1], 0.0, 0.0])
        self.P = np.diag([sigma**2, sigma**2, 1.0, 1.0])

    def predict(self, dt: float, q: float) -> None:
        if dt <= 0:
            return
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.array([[dt**2 / 2, 0], [0, dt**2 / 2], [dt, 0], [0, dt]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + G @ G.T * q**2

    def update(self, z: np.ndarray, sigma: float) -> None:
        Hm = np.eye(2, 4)
        S = Hm @ self.P @ Hm.T + np.eye(2) * sigma**2
        K = self.P @ Hm.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - Hm @ self.x)
        self.P = (np.eye(4) - K @ Hm) @ self.P

    @property
    def xy(self) -> np.ndarray:
        return self.x[:2]

    @property
    def pos_sigma(self) -> float:
        return float(np.sqrt(max(self.P[0, 0], self.P[1, 1])))


@dataclass
class GlobalTrack:
    gid: int
    kf: Kalman2D
    first_ts: float
    last_ts: float
    cameras: dict[str, int] = field(default_factory=dict)  # kamera -> mahalliy trek
    person_id: int | None = None
    hits: int = 1
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def xy(self) -> np.ndarray:
        return self.kf.xy


class FloorFusion:
    def __init__(
        self,
        cfg: FusionSettings | None = None,
        app_sim: Callable[[Obs, GlobalTrack], float | None] | None = None,
    ) -> None:
        self.cfg = cfg or FusionSettings()
        self.app_sim = app_sim
        self.tracks: dict[int, GlobalTrack] = {}
        self.bindings: dict[tuple[str, int], int] = {}
        self.ids = itertools.count(1)
        self.ts: float | None = None
        self.ended: list[GlobalTrack] = []
        self.crowded: set[int] = set()

    def sigma(self, role: str, estimated: bool) -> float:
        s = self.cfg.sigma.get(role, 0.5)
        return s * (self.cfg.estimated_foot_factor if estimated else 1.0)

    # --- asosiy sikl ------------------------------------------------------------

    def update(self, obs: list[Obs], ts: float) -> list[GlobalTrack]:
        cfg = self.cfg
        dt = 0.0 if self.ts is None else ts - self.ts
        self.ts = ts
        for g in self.tracks.values():
            g.kf.predict(dt, cfg.process_noise)
        assigned: dict[int, list[Obs]] = defaultdict(list)
        leftover: list[Obs] = []
        by_cam: dict[str, list[Obs]] = defaultdict(list)
        for o in obs:
            by_cam[o.camera_id].append(o)
        gids = list(self.tracks)
        # Yaqin turgan (kesishayotgan) odamlarda kamera treklari almashib ketishi mumkin:
        # ularda oldingi bog'lanish chegirmasi berilmaydi, harakat bashorati hal qiladi.
        self.crowded = set()
        pts = {g: self.tracks[g].xy for g in gids}
        for a, b in itertools.combinations(gids, 2):
            if np.linalg.norm(pts[a] - pts[b]) < cfg.crowd_m:
                self.crowded.update((a, b))
        for cam_obs in by_cam.values():
            if not gids:
                leftover.extend(cam_obs)
                continue
            C = np.array([[self._cost(o, self.tracks[g]) for g in gids] for o in cam_obs])
            rows, cols = linear_sum_assignment(C)
            used = set()
            for r, c in zip(rows, cols, strict=True):
                if C[r, c] < INF / 2:
                    assigned[gids[c]].append(cam_obs[r])
                    used.add(r)
            leftover.extend(o for i, o in enumerate(cam_obs) if i not in used)
        for gid, lst in assigned.items():
            self._apply(self.tracks[gid], lst, ts)
        for group in self._cluster(leftover):
            z, s = self._fuse(group)
            g = GlobalTrack(next(self.ids), Kalman2D(z, s), ts, ts)
            self.tracks[g.gid] = g
            self._apply(g, group, ts, new=True)
        self.ended = []
        for gid in [g for g, t in self.tracks.items() if ts - t.last_ts > cfg.lost_s]:
            t = self.tracks.pop(gid)
            self.ended.append(t)
            for key in [k for k, v in self.bindings.items() if v == gid]:
                del self.bindings[key]
        return [t for t in self.tracks.values() if t.last_ts == ts]

    def _cost(self, o: Obs, g: GlobalTrack) -> float:
        cfg = self.cfg
        known = None if g.person_id == o.revoked else g.person_id
        if o.person_id is not None and known is not None and o.person_id != known:
            return INF
        # masofa noaniqlik bilan normallanadi: bashorat va o'lchov sigmasi
        d = float(np.linalg.norm(o.xy - g.xy))
        tol = np.hypot(g.kf.pos_sigma, o.sigma)
        gate = max(cfg.gate_m, 2.5 * tol)
        if d > gate:
            return INF
        c = d / gate
        bound = self.bindings.get((o.camera_id, o.local_id)) == g.gid
        if bound and g.gid not in self.crowded:
            c -= cfg.bind_bonus
        elif self.app_sim is not None and cfg.app_weight > 0:
            s = self.app_sim(o, g)
            if s is not None:
                c += cfg.app_weight * (1.0 - s)
        if o.person_id is not None and o.person_id == g.person_id:
            c -= cfg.face_bonus
        return c

    def _apply(self, g: GlobalTrack, lst: list[Obs], ts: float, new: bool = False) -> None:
        z, s = self._fuse(lst)
        if not new:
            g.kf.update(z, s)
            g.hits += 1
        g.last_ts = ts
        g.data["waiting"] = any(o.waiting for o in lst)
        for o in lst:
            prev = self.bindings.get((o.camera_id, o.local_id))
            if prev is not None and prev != g.gid and prev in self.tracks:
                self.tracks[prev].cameras.pop(o.camera_id, None)
            self.bindings[(o.camera_id, o.local_id)] = g.gid
            g.cameras[o.camera_id] = o.local_id
        self._face(g, lst)

    def _face(self, g: GlobalTrack, lst: list[Obs]) -> None:
        """Shaxs = hozir bog'langan kamera treklarining yuz qarori (ko'pchiligi)."""
        faces: dict[tuple[str, int], int] = g.data.setdefault("faces", {})
        for o in lst:
            key = (o.camera_id, o.local_id)
            if o.revoked is not None and faces.get(key) == o.revoked:
                g.data["revoked"] = o.revoked
            if o.person_id is not None:
                faces[key] = o.person_id
            else:  # kamera trekida yuz qarori yo'q (bekor qilingan yoki hali qilinmagan)
                faces.pop(key, None)
        for key in [k for k in faces if g.cameras.get(k[0]) != k[1]]:
            del faces[key]  # kamera treki boshqa umumiy trekka o'tgan yoki tugagan
        g.person_id = Counter(faces.values()).most_common(1)[0][0] if faces else None

    @staticmethod
    def _fuse(lst: list[Obs]) -> tuple[np.ndarray, float]:
        """Bir nechta kamera o'lchovi: noaniqlik bo'yicha og'irlikli o'rtacha."""
        w = np.array([1.0 / o.sigma**2 for o in lst])
        z = (np.stack([o.xy for o in lst]) * w[:, None]).sum(0) / w.sum()
        return z, float(1.0 / np.sqrt(w.sum()))

    def _cluster(self, obs: list[Obs]) -> list[list[Obs]]:
        """Har xil kameralardagi bir-biriga yaqin yangi kuzatuvlar = bitta odam."""
        groups: list[list[Obs]] = []
        for o in sorted(obs, key=lambda x: x.sigma):
            best, best_d = None, self.cfg.merge_m
            for gr in groups:
                if any(x.camera_id == o.camera_id for x in gr):
                    continue
                if any(x.person_id not in (None, o.person_id) for x in gr if o.person_id):
                    continue
                d = float(np.linalg.norm(gr[0].xy - o.xy))
                if d <= best_d:
                    best, best_d = gr, d
            if best is None:
                groups.append([o])
            else:
                best.append(o)
        return groups

    def forget(self, camera_id: str, local_id: int) -> None:
        """Kamera treki tugadi."""
        gid = self.bindings.pop((camera_id, local_id), None)
        g = self.tracks.get(gid) if gid is not None else None
        if g is not None and g.cameras.get(camera_id) == local_id:
            del g.cameras[camera_id]
            faces = g.data.get("faces", {})
            if faces.pop((camera_id, local_id), None) is not None:
                g.person_id = Counter(faces.values()).most_common(1)[0][0] if faces else None

    def gid_of(self, camera_id: str, local_id: int) -> int | None:
        return self.bindings.get((camera_id, local_id))
