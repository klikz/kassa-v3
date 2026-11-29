"""`vision` ichidagi pol xaritasi bosqichi: kamera treklari -> chizmadagi umumiy treklar.

Kalibrovka (faol chizma, `floor` tekisligi) bazadan olinadi va 60 s da bir yangilanadi.
Kalibrovkasi yo'q kamera umumiy trekka qo'shilmaydi. Natija:
- trekda `floor` = {gid, x, y};
- Redis `kassa:floor` (oxirgi holat) va `kassa:floor` kanali (jonli chizma, T2.7).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from loguru import logger

from app.logic import calibration
from app.logic.appearance import upper_only_for
from app.logic.fusion import FloorFusion, FusionSettings, GlobalTrack, Obs
from app.vision.reid import KP_THR, L_ANK, L_HIP, L_SH, R_ANK, R_HIP, R_SH

KEY = "kassa:floor"


def foot_point(box: np.ndarray, kps: np.ndarray | None, shape: tuple[int, ...]):
    """Oyoq nuqtasi (kadr pikselida) va u taxminiymi.

    To'piqlar ko'rinsa ularning o'rtasi. Stol yoki kadr cheti oyoqni to'ssa, son va yelkadan
    taxmin qilinadi (oyoq uzunligi ~1.7 tors); ramkaning pastki chetiga tayanilmaydi, chunki
    u stol chetida bo'ladi va odamni kameraga yaqinroq ko'rsatadi.
    """
    h = shape[0]
    x1, _y1, x2, y2 = (float(v) for v in box[:4])
    if kps is not None:
        ank = [kps[i, :2] for i in (L_ANK, R_ANK) if kps[i, 2] >= KP_THR]
        if ank and y2 < h - 3:
            p = np.mean(ank, axis=0)
            return np.array([p[0], p[1]]), False
        if all(kps[i, 2] >= KP_THR for i in (L_SH, R_SH, L_HIP, R_HIP)):
            sh = (kps[L_SH, :2] + kps[R_SH, :2]) / 2
            hip = (kps[L_HIP, :2] + kps[R_HIP, :2]) / 2
            return hip + (hip - sh) * 1.7, True
    return np.array([(x1 + x2) / 2, y2]), True


@dataclass
class CameraModel:
    camera_id: str
    H: np.ndarray  # kadrga nisbiy koordinata (0..1) -> chizma (m)
    role: str

    def to_plan(self, pt: np.ndarray, frame_wh: tuple[int, int]) -> np.ndarray:
        p = np.asarray(pt, np.float64) / frame_wh  # kalibrovka nuqtalari kadrga nisbiy
        return calibration.apply(self.H, p[None])[0]


def load_cameras(db) -> dict[str, CameraModel]:
    from sqlalchemy import select

    from app.storage.models import Calibration, Camera, Floorplan, Plane

    fp = db.scalar(select(Floorplan).where(Floorplan.is_active.is_(True)))
    if fp is None:
        return {}
    roles = {c.id: c.role.value for c in db.scalars(select(Camera))}
    out = {}
    rows = db.scalars(
        select(Calibration).where(
            Calibration.floorplan_id == fp.id, Calibration.plane == Plane.floor
        ).order_by(Calibration.id)
    )  # fmt: skip
    for c in rows:
        out[c.camera_id] = CameraModel(
            c.camera_id, np.asarray(c.homography, np.float64), roles.get(c.camera_id, "general")
        )
    return out


class FloorStage:
    def __init__(
        self,
        session_factory: Callable[[], Any] | None = None,
        redis: Any | None = None,
        appearance: Any | None = None,  # AppearanceStage (kiyim o'xshashligi uchun)
        cameras: dict[str, CameraModel] | None = None,
        cfg: FusionSettings | None = None,
    ) -> None:
        self.Session = session_factory
        self.redis = redis
        self.appearance = appearance
        self.cameras = cameras or {}
        self.fusion = FloorFusion(cfg, app_sim=self._app_sim if appearance else None)
        self.loaded = -1e9 if cameras is None else float("inf")
        self.warned = False
        self.stats = {"tracks": 0}

    def reload(self, now: float) -> None:
        if self.Session is None or now - self.loaded < 60:
            return
        self.loaded = now
        try:
            with self.Session() as db:
                self.cameras = load_cameras(db)
                from app.logic.fusion import SETTINGS_KEY
                from app.storage.settings import get_setting

                self.fusion.cfg = get_setting(db, SETTINGS_KEY, FusionSettings)
        except Exception as e:  # noqa: BLE001
            logger.warning("kalibrovka o'qilmadi: {}", e)
            return
        if not self.cameras and not self.warned:
            logger.warning("Pol kalibrovkasi yo'q: umumiy trek hisoblanmaydi (/floorplan)")
            self.warned = True

    def _app_sim(self, o: Obs, g: GlobalTrack) -> float | None:
        cam, lid = o.extra
        prof = self.appearance.profile(cam, lid)
        if prof is None or not len(prof):
            return None
        best = None
        for gcam, glid in g.cameras.items():
            gp = self.appearance.profile(gcam, glid)
            if gp is None or not len(gp):
                continue
            up = upper_only_for(self.appearance.role(cam), self.appearance.role(gcam))
            sc = prof.similarity(gp, up, self.appearance.cfg)
            if sc is not None and (best is None or sc.total > best):
                best = sc.total
        return best

    def process(self, items: list[tuple[str, np.ndarray, list, Any]], ts: float) -> None:
        """items: (kamera, kadr, faol treklar, nuqtalar | None)."""
        self.reload(time.monotonic())
        if not self.cameras:
            return
        obs: list[Obs] = []
        tracks_by_key = {}
        for cam, frame, tracks, kps in items:
            cm = self.cameras.get(cam)
            if cm is None:
                continue
            h, w = frame.shape[:2]
            for t in tracks:
                if t.det_index < 0:
                    continue
                k = kps[t.det_index] if kps is not None and t.det_index < len(kps) else None
                pt, est = foot_point(t.box, k, frame.shape)
                xy = cm.to_plan(pt, (w, h))
                if not np.isfinite(xy).all():
                    continue
                p = t.data.get("person")
                pid = p["person_id"] if p and p.get("method") == "YUZ" else None
                obs.append(Obs(cam, t.id, xy, self.fusion.sigma(cm.role, est), pid, (cam, t.id)))
                tracks_by_key[(cam, t.id)] = t
        active = self.fusion.update(obs, ts)
        for (cam, lid), t in tracks_by_key.items():
            gid = self.fusion.gid_of(cam, lid)
            g = self.fusion.tracks.get(gid) if gid else None
            if g is not None:
                t.data["floor"] = {"gid": gid, "x": round(float(g.xy[0]), 2),
                                   "y": round(float(g.xy[1]), 2)}  # fmt: skip
        self.stats["tracks"] = max(self.stats["tracks"], max(self.fusion.tracks, default=0))
        if self.redis is not None:
            js = json.dumps({"ts": ts, "tracks": [self.payload(g) for g in active]},
                            separators=(",", ":"))  # fmt: skip
            pipe = self.redis.pipeline(transaction=False)
            pipe.set(KEY, js, ex=5)
            pipe.publish(KEY, js)
            pipe.execute()

    @staticmethod
    def payload(g: GlobalTrack) -> dict[str, Any]:
        return {
            "gid": g.gid,
            "x": round(float(g.xy[0]), 2),
            "y": round(float(g.xy[1]), 2),
            "vx": round(float(g.kf.x[2]), 2),
            "vy": round(float(g.kf.x[3]), 2),
            "cameras": g.cameras,
            "person_id": g.person_id,
        }

    def forget(self, camera_id: str, track_id: int) -> None:
        self.fusion.forget(camera_id, track_id)
