"""`vision` ichidagi pol xaritasi bosqichi: kamera treklari -> chizmadagi umumiy treklar.

Kalibrovka (faol chizma, `floor` tekisligi) bazadan olinadi va 60 s da bir yangilanadi.
Kalibrovkasi yo'q kamera umumiy trekka qo'shilmaydi. Natija:
- trekda `floor` = {gid, x, y, desk}; `desk` = {till, side, edge_m}: odam qaysi kassa stolining
  qaysi tomonida (kassir yoki mijoz). Stol hodisalarida rol shundan olinadi: kamera kadridagi
  zonalarga qaraganda ishonchli (kassir orqasidagi kamerada odamning sonlari kadrga sig'maydi);
- POL yorlig'i: umumiy trek yuz bilan tanilgan bo'lsa (biror kamerada), shu trekka bog'langan
  boshqa kamera treklariga ism `method="POL"` bilan o'tadi. Yaqinida boshqa odam bo'lsa
  (treklar almashishi mumkin) yoki trek hali yangi bo'lsa o'tmaydi;
- xodim yuzi ko'rinmasa ham uni tanasi bo'yicha ushlab turgan `TANA` yorlig'i (`staffstage.py`,
  oldingi sikldan) umumiy trek shaxsi sifatida olinadi (pol xaritasi orqali o'tgani bundan mustasno:
  o'zini o'zi kuchaytirmasin);
- ehtimoliy xodim: yuzidan tanilgan mehmon kassir tomonida qancha turgani sanaladi
  (`app/logic/staffhint.py`), panel uni xodim qilishni taklif qiladi;
- Redis `kassa3:floor` (oxirgi holat) va `kassa3:floor` kanali (jonli chizma, T2.7).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from loguru import logger

from app.logic import calibration, camerapose
from app.logic.appearance import upper_only_for
from app.logic.camerapose import Pose
from app.logic.floorplan import desk_side
from app.logic.fusion import FloorFusion, FusionSettings, GlobalTrack, Obs
from app.logic.staffhint import SeatTally
from app.logic.staffwear import is_staff
from app.vision.reid import KP_THR, L_ANK, L_HIP, L_SH, R_ANK, R_HIP, R_SH

KEY = "kassa3:floor"
METHOD = "POL"
DESK_MIN_HITS = 3  # stol tomoni faqat barqaror umumiy trekda


def _floor_person(p: dict | None) -> bool:
    """Yorliq umumiy trek shaxsiga dalilmi: o'z yuzi yoki xodimning tana qulfi (pol orqali emas)."""
    if not p or p.get("person_id") is None:
        return False
    if p.get("method") == "YUZ":
        return True
    return p.get("method") == "TANA" and p.get("via") != "pol" and is_staff(p.get("role"))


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


# Oyog'i ko'rinmagan odam: tana nuqtasi qaysi balandlikda (m). O'tirgan kassir yoki divandagi
# mijoz uchun "tik turibdi" farazi uni kameradan 0.5-1 m uzoqqa qo'yadi.
HIP_Z = {"stand": 0.92, "sit": 0.52}
SHOULDER_Z = {"stand": 1.42, "sit": 1.08}  # o'tirganda yelka oldinga engashgan: biroz past


def _mid(kps: np.ndarray, a: int, b: int) -> np.ndarray | None:
    if kps[a, 2] >= KP_THR and kps[b, 2] >= KP_THR:
        return (kps[a, :2] + kps[b, :2]) / 2
    return None


def body_point(cm: CameraModel, box: np.ndarray, kps: np.ndarray | None,
               shape: tuple[int, ...], desks: list | None = None,
               waiting: bool = False) -> tuple[np.ndarray, bool, str]:  # fmt: skip
    """Chizmadagi joy (m), u taxminiymi va qanday olingani ("oyoq", "son", "yelka", "ramka").

    To'piqlar ko'rinsa - pol. Aks holda (stol yoki kadr cheti to'sgan) son yoki yelka o'rtasi
    kamera modeli bilan o'z balandligidagi tekislikka o'tkaziladi: o'tirgan (kutish joyida yoki
    o'tirgan farazi stolning kassir tomoniga tushsa) yoki tik turgan. Kamera modeli yo'q bo'lsa
    eski taxmin (`foot_point`)."""
    h, w = shape[:2]
    if cm.pose is None or kps is None:
        pt, est = foot_point(box, kps, shape)
        return cm.to_plan(pt, (w, h)), est, "ramka" if est else "oyoq"
    y2 = float(box[3])
    ank = [kps[i, :2] for i in (L_ANK, R_ANK) if kps[i, 2] >= KP_THR]
    # ikkala son ko'rinmasa to'piqlarga ishonilmaydi: stol yoki kadr cheti to'sgan odamda
    # model ularni o'ylab topadi (kameraga yaqin o'tirgan kassir mijoz tomonga tushardi)
    hips = max(kps[L_HIP, 2], kps[R_HIP, 2]) >= KP_THR
    if ank and hips and y2 < h - 3:
        return cm.to_plan(np.mean(ank, axis=0), (w, h)), False, "oyoq"
    for name, pt, zs in (("son", _mid(kps, L_HIP, R_HIP), HIP_Z),
                         ("yelka", _mid(kps, L_SH, R_SH), SHOULDER_Z)):  # fmt: skip
        if pt is None:
            continue
        sit = cm.to_plan(pt, (w, h), zs["sit"])
        if not np.isfinite(sit).all():
            continue
        seated = waiting
        if not seated and desks:
            d = desk_side(sit, desks)
            seated = bool(d and d["side"] == "cashier")
        xy = sit if seated else cm.to_plan(pt, (w, h), zs["stand"])
        return xy, True, name
    pt, est = foot_point(box, kps, shape)
    return cm.to_plan(pt, (w, h)), est, "ramka"


@dataclass
class CameraModel:
    camera_id: str
    H: np.ndarray  # kadrga nisbiy koordinata (0..1) -> chizma (m), pol tekisligi
    role: str
    pose: Pose | None = None  # to'liq kamera modeli: linza egriligi va istalgan balandlik

    def to_plan(self, pt: np.ndarray, frame_wh: tuple[int, int], z: float = 0.0) -> np.ndarray:
        p = np.asarray(pt, np.float64) / frame_wh  # kalibrovka nuqtalari kadrga nisbiy
        if self.pose is not None:
            xy = camerapose.image_to_plane(self.pose, p[None], z)[0]
            # nur tekislikni kamera ortida kesadi (ufqdan yuqori nuqta): joy yo'q
            if not np.isfinite(camerapose.project(self.pose, np.array([[*xy, z]]))).all():
                return np.array([np.nan, np.nan])
            return xy
        return calibration.apply(self.H, p[None])[0]


POSE_MAX_DIFF_M = 0.15  # model pol kalibrovkasidan shundan ko'p farq qilsa ishlatilmaydi


def pose_for(cam: dict | None, H: np.ndarray, image_points: list | None) -> Pose | None:
    """Chizmadagi kamera modeli, agar u shu kameraning pol kalibrovkasiga mos bo'lsa.

    Kalibrovka keyin panelda nuqtalar bilan qayta qilinsa, eski model unga zid bo'lib qoladi:
    u holda homografiya ishlatiladi."""
    m = (cam or {}).get("model")
    if not m:
        return None
    try:
        pose = Pose(**m)
    except Exception as e:  # noqa: BLE001
        logger.warning("{}: kamera modeli o'qilmadi: {}", (cam or {}).get("camera_id"), e)
        return None
    pts = np.asarray(image_points or [], np.float64).reshape(-1, 2)
    if len(pts):
        diff = np.linalg.norm(
            camerapose.image_to_plane(pose, pts, 0.0) - calibration.apply(H, pts), axis=1
        )
        if not np.isfinite(diff).all() or float(np.median(diff)) > POSE_MAX_DIFF_M:
            logger.warning(
                "{}: kamera modeli pol kalibrovkasiga mos emas (median {:.2f} m), homografiya "
                "ishlatiladi",
                cam.get("camera_id"),
                float(np.nanmedian(diff)),
            )
            return None
    return pose


def load_cameras(db) -> dict[str, CameraModel]:
    from sqlalchemy import select

    from app.storage.models import Calibration, Camera, Floorplan, Plane

    fp = db.scalar(select(Floorplan).where(Floorplan.is_active.is_(True)))
    if fp is None:
        return {}
    roles = {c.id: c.role.value for c in db.scalars(select(Camera))}
    placed = {c["camera_id"]: c for c in (fp.data or {}).get("cameras", [])}
    out = {}
    rows = db.scalars(
        select(Calibration).where(
            Calibration.floorplan_id == fp.id, Calibration.plane == Plane.floor
        ).order_by(Calibration.id)
    )  # fmt: skip
    for c in rows:
        H = np.asarray(c.homography, np.float64)
        out[c.camera_id] = CameraModel(
            c.camera_id, H, roles.get(c.camera_id, "general"),
            pose_for(placed.get(c.camera_id), H, c.image_points),
        )  # fmt: skip
    return out


def load_desks(db) -> list:
    from sqlalchemy import select

    from app.logic.floorplan import FloorplanData
    from app.storage.models import Floorplan

    fp = db.scalar(select(Floorplan).where(Floorplan.is_active.is_(True)))
    return FloorplanData.model_validate(fp.data).desks if fp is not None else []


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
        self.stats = {"tracks": 0, "labels": 0}
        self.names: dict[int, dict[str, Any]] = {}  # shaxs -> {name, role} (YUZ yorlig'idan)
        self.desks: list = []  # faol chizmadagi stollar (`floorplan.Desk`)
        self.seats = SeatTally()

    def reload(self, now: float) -> None:
        if self.Session is None or now - self.loaded < 60:
            return
        self.loaded = now
        try:
            with self.Session() as db:
                self.cameras = load_cameras(db)
                self.desks = load_desks(db)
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
        for _cam, _frame, tracks, _kps in items:
            for t in tracks:
                p = t.data.get("person") or {}
                if p.get("method") == METHOD:
                    del t.data["person"]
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
                xy, est, _how = body_point(cm, t.box, k, frame.shape, self.desks,
                                           bool(t.data.get("waiting")))  # fmt: skip
                if not np.isfinite(xy).all():
                    continue
                p = t.data.get("person")
                pid = p["person_id"] if _floor_person(p) else None
                if pid is not None:
                    self.names[pid] = {"name": p.get("name"), "role": p.get("role")}
                obs.append(Obs(cam, t.id, xy, self.fusion.sigma(cm.role, est), pid, (cam, t.id),
                               t.data.get("face_revoked"),
                               bool(t.data.get("waiting"))))  # fmt: skip
                tracks_by_key[(cam, t.id)] = t
        active = self.fusion.update(obs, ts)
        for (cam, lid), t in tracks_by_key.items():
            gid = self.fusion.gid_of(cam, lid)
            g = self.fusion.tracks.get(gid) if gid else None
            if g is not None:
                t.data["floor"] = {"gid": gid, "x": round(float(g.xy[0]), 2),
                                   "y": round(float(g.xy[1]), 2)}  # fmt: skip
                if self.desks and g.hits >= DESK_MIN_HITS:
                    t.data["floor"]["desk"] = desk_side(g.xy, self.desks)
        self._seats(ts)
        self._label(items, tracks_by_key)
        self.stats["tracks"] = max(self.stats["tracks"], max(self.fusion.tracks, default=0))
        if self.redis is not None:
            js = json.dumps({"ts": ts, "tracks": [self.payload(g) for g in active]},
                            separators=(",", ":"))  # fmt: skip
            pipe = self.redis.pipeline(transaction=False)
            pipe.set(KEY, js, ex=5)
            pipe.publish(KEY, js)
            pipe.execute()

    def _seats(self, ts: float) -> None:
        """Kassir tomonida turgan, yuzidan tanilgan mehmonlar (ehtimoliy xodim)."""
        seated = set()
        for g in self.fusion.tracks.values():
            if g.person_id is None or g.last_ts != self.fusion.ts or g.hits < DESK_MIN_HITS:
                continue
            if (self.names.get(g.person_id) or {}).get("role") not in (None, "mehmon"):
                continue
            d = desk_side(g.xy, self.desks) if self.desks else None
            if d and d["side"] == "cashier":
                seated.add(g.person_id)
        self.seats.step(ts, seated)
        try:
            self.seats.flush(self.redis, ts)
        except Exception as e:  # noqa: BLE001 - taklif hisobi tahlilni to'xtatmasin
            logger.warning("xodim taklifi yozilmadi: {}", e)

    def _label(self, items, tracks_by_key) -> None:
        f = self.fusion
        for cam, _frame, tracks, _kps in items:
            busy = {p["person_id"] for t in tracks
                    if (p := t.data.get("person")) and p.get("method") == "YUZ"}  # fmt: skip
            for t in tracks:
                if (cam, t.id) not in tracks_by_key:
                    continue
                p = t.data.get("person")
                if p is not None and p.get("method") != "KIYIM":
                    continue
                gid = f.gid_of(cam, t.id)
                g = f.tracks.get(gid) if gid is not None else None
                if g is None or g.person_id is None or g.person_id in busy:
                    continue
                if gid in f.crowded or g.hits < f.cfg.label_min_hits:
                    continue
                if t.data.get("face_revoked") == g.person_id:
                    continue
                n = self.names.get(g.person_id) or {}
                t.data["person"] = {
                    "person_id": g.person_id, "name": n.get("name") or f"#{g.person_id}",
                    "role": n.get("role"), "method": METHOD,
                    "conf": round(min(1.0, g.hits / (2 * f.cfg.label_min_hits)), 2),
                    "via": f"gid:{gid}",
                }  # fmt: skip
                busy.add(g.person_id)
                self.stats["labels"] += 1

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
