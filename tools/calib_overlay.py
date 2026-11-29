"""Kalibrovkani ko'z bilan tekshirish (T3.3): jonli kadr ustiga pol kalibrovkasi orqali chizma
(1 m to'r, xona chegarasi, eshik, stollar) va kamera zonalari chiziladi.

    uv run python -m tools.calib_overlay        # data/calib_check/<kamera>.jpg

Ranglar: kulrang - 1 m to'r, oq - xona chegarasi, yashil - eshik va kirish chizig'i,
sariq - stol (pol balandligida), ko'k - avtomatik zonalar, qizil - qo'lda chizilgan zonalar.
To'r pol chiziqlariga (plitka, devor tagi) mos tushsa kalibrovka to'g'ri.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np


def project(H: np.ndarray, pts: np.ndarray, wh: tuple[int, int]) -> np.ndarray | None:
    Hi = np.linalg.inv(H)
    p = np.hstack([pts, np.ones((len(pts), 1))]) @ Hi.T
    if (p[:, 2] <= 1e-9).any():
        return None
    return (p[:, :2] / p[:, 2:3]) * wh


def poly(img, pts, color, closed=True, th=2):
    if pts is None or len(pts) < 2 or not np.isfinite(pts).all() or np.abs(pts).max() > 1e5:
        return
    cv2.polylines(img, [pts.astype(np.int32)], closed, color, th, cv2.LINE_AA)


def frame_from_recording(cam_dir: Path) -> np.ndarray | None:
    """Recorder yozgan oxirgi tugallangan segmentdan kadr (kameraga qo'shimcha ulanishsiz)."""
    import subprocess

    segs = sorted(cam_dir.glob("*.mkv"))[:-1]  # oxirgisi hali yozilmoqda
    if not segs:
        return None
    cmd = ["ffmpeg", "-loglevel", "error", "-ss", "5", "-i", str(segs[-1]), "-frames:v", "1",
           "-vf", "scale=1280:-2", "-f", "image2pipe", "-vcodec", "png", "-"]  # fmt: skip
    r = subprocess.run(cmd, capture_output=True, timeout=60)
    if r.returncode or not r.stdout:
        return None
    return cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR)


def main() -> None:
    from sqlalchemy import select

    from app.capture.cameras import grab_snapshot, source_config
    from app.config import get_settings
    from app.logic.floorplan import FloorplanData, desk_corners, door_line, door_zone
    from app.storage.db import SessionLocal
    from app.storage.models import Calibration, Camera, Floorplan, Plane, Zone

    s = get_settings()
    out_dir = s.data_dir / "calib_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    with SessionLocal() as db:
        fp = db.scalar(select(Floorplan).where(Floorplan.is_active.is_(True)))
        if fp is None:
            raise SystemExit("Faol chizma yo'q")
        plan = FloorplanData.model_validate(fp.data)
        q = select(Calibration).where(Calibration.floorplan_id == fp.id,
                                      Calibration.plane == Plane.floor)  # fmt: skip
        cals = db.scalars(q).all()
        for cal in cals:
            cam = db.get(Camera, cal.camera_id)
            img = frame_from_recording(s.data_dir / "recordings" / cam.id)
            if img is None:  # yozuv yo'q: kameradan (yangi ulanish)
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "f.jpg"
                    grab_snapshot(source_config(cam, s), path, width=1280)
                    img = cv2.imread(str(path))
            wh = (img.shape[1], img.shape[0])
            H = np.asarray(cal.homography, np.float64)
            W, Hh = plan.room.width, plan.room.height
            for x in np.arange(0, W + 1e-6, 1.0):
                line = np.array([[x, y] for y in np.linspace(0, Hh, 30)])
                poly(img, project(H, line, wh), (150, 150, 150), False, 1)
            for y in np.arange(0, Hh + 1e-6, 1.0):
                line = np.array([[x, y] for x in np.linspace(0, W, 30)])
                poly(img, project(H, line, wh), (150, 150, 150), False, 1)
            room = np.array([[0, 0], [W, 0], [W, Hh], [0, Hh]], float)
            poly(img, project(H, room, wh), (255, 255, 255), True, 2)
            for d in plan.doors:
                poly(img, project(H, door_zone(d, plan.room), wh), (60, 200, 60), True, 2)
                poly(img, project(H, door_line(d, plan.room), wh), (60, 255, 60), False, 3)
            for d in plan.desks:
                poly(img, project(H, desk_corners(d), wh), (0, 220, 255), True, 2)
            for z in db.scalars(select(Zone).where(Zone.camera_id == cam.id)):
                pts = np.asarray(z.points, float) * wh
                color = (255, 140, 40) if z.auto else (40, 40, 255)
                poly(img, pts, color, z.kind.value == "polygon", 1 if z.auto else 2)
                c = pts.mean(0).astype(int)
                cv2.putText(img, z.purpose, tuple(c), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            # kalibrovka nuqtalari: kadrdagi joyi (oq doira) va chizmadan qaytarilgani (qizil x)
            ip = np.asarray(cal.image_points, float) * wh
            back = project(H, np.asarray(cal.plan_points, float), wh)
            for i, p in enumerate(ip):
                cv2.circle(img, tuple(p.astype(int)), 6, (255, 255, 255), 2)
                if back is not None:
                    q = tuple(back[i].astype(int))
                    cv2.drawMarker(img, q, (0, 0, 255), cv2.MARKER_TILTED_CROSS, 10, 2)
            label = f"{cam.id}: {len(cal.image_points)} nuqta, xato {cal.error_m * 100:.0f} sm"
            if len(cal.image_points) < 5:
                label += " (4 nuqta: xato baholanmagan)"
            cv2.putText(img, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(img, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            out = out_dir / f"{cam.id}.jpg"
            cv2.imwrite(str(out), img)
            print(out)


if __name__ == "__main__":
    main()
