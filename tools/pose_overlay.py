"""Kamera modeli (joy, burchaklar, linza egriligi) bo'yicha kadr ustiga chizma chizish.

    uv run python -m tools.pose_overlay cam-general '{"yaw": -105, "pitch": 49, "hfov": 105}' \\
        [--plan '{"room": {"width": 6, "height": 6}}'] [--out fayl.jpg] [--frame kadr.png]

Ko'rinadi: 0.5 m pol to'ri (kulrang), xona poli chegarasi (oq), devor burchaklari (moviy, 0-2.7 m),
eshik (yashil, 2.05 m), stollar yuzasi (sariq, stol balandligida) va oyog'i (to'q sariq, polda).
Pose'ning berilmagan qiymatlari chizmadagi kamera joyidan olinadi.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from app.logic.camerapose import Pose, project


def _line(img, p: Pose, pts3d, color, th=2):
    pts3d = np.asarray(pts3d, float)
    # egrilik tufayli chiziqni zich nuqtalar bilan chizamiz
    dense = []
    for a, b in zip(pts3d[:-1], pts3d[1:], strict=True):
        for t in np.linspace(0, 1, 25):
            dense.append(a + (b - a) * t)
    dense = np.array(dense)
    uv = project(p, dense) * [img.shape[1], img.shape[0]]
    # kadrdan ancha tashqaridagi nuqtani linza modeli kadr ichiga "qaytarib" qo'yadi (r katta
    # bo'lganda manfiy k1): ideal (egriliksiz) proyeksiya kadr atrofida bo'lgan nuqtalargina
    ideal = project(p.model_copy(update={"k1": 0.0}), dense)
    near = np.isfinite(ideal).all(1) & (ideal > -0.25).all(1) & (ideal < 1.25).all(1)
    seg = []
    for q, ok in zip(uv, near, strict=True):
        if ok and np.isfinite(q).all() and np.abs(q).max() < 1e4:
            seg.append(q)
        elif len(seg) > 1:
            cv2.polylines(img, [np.array(seg, np.int32)], False, color, th, cv2.LINE_AA)
            seg = []
        else:
            seg = []
    if len(seg) > 1:
        cv2.polylines(img, [np.array(seg, np.int32)], False, color, th, cv2.LINE_AA)


def render(img: np.ndarray, p: Pose, plan) -> np.ndarray:
    from app.logic.floorplan import desk_corners

    out = img.copy()
    W, H = plan.room.width, plan.room.height
    for x in np.arange(0, W + 1e-6, 0.5):
        _line(out, p, [[x, 0, 0], [x, H, 0]], (110, 110, 110), 1)
    for y in np.arange(0, H + 1e-6, 0.5):
        _line(out, p, [[0, y, 0], [W, y, 0]], (110, 110, 110), 1)
    _line(out, p, [[0, 0, 0], [W, 0, 0], [W, H, 0], [0, H, 0], [0, 0, 0]], (255, 255, 255), 2)
    for cx, cy in ((0, 0), (W, 0), (W, H), (0, H)):
        _line(out, p, [[cx, cy, 0], [cx, cy, 2.7]], (255, 200, 0), 2)
    for d in plan.doors:
        a, b = np.array([d.x1, d.y1]), np.array([d.x2, d.y2])
        _line(out, p, [[*a, 0], [*a, 2.05], [*b, 2.05], [*b, 0]], (60, 230, 60), 2)
    for d in plan.desks:
        c = desk_corners(d)
        top = [[x, y, d.height] for x, y in [*c, c[0]]]
        _line(out, p, top, (0, 230, 255), 2)
        _line(out, p, [[x, y, 0] for x, y in [*c, c[0]]], (0, 140, 255), 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("camera")
    ap.add_argument(
        "pose",
        nargs="?",
        default="{}",
        help="JSON: yaw, pitch, roll, hfov, k1, x, y, height (yo'q: chizmadagi model)",
    )
    ap.add_argument("--plan", help="chizmaga JSON o'zgartirish (room, doors, desks)")
    ap.add_argument("--frame")
    ap.add_argument("--out")
    args = ap.parse_args()

    from sqlalchemy import select

    from app.config import get_settings
    from app.logic.floorplan import FloorplanData
    from app.storage.db import SessionLocal
    from app.storage.models import Floorplan
    from tools.calib_overlay import frame_from_recording

    with SessionLocal() as db:
        fp = db.scalar(select(Floorplan).where(Floorplan.is_active.is_(True)))
        data = dict(fp.data)
    if args.plan:
        data.update(json.loads(args.plan))
    plan = FloorplanData.model_validate(data)
    cam = next(c for c in plan.cameras if c.camera_id == args.camera)
    rec = get_settings().data_dir / "recordings" / args.camera
    img = cv2.imread(args.frame) if args.frame else frame_from_recording(rec)
    base = {"x": cam.x, "y": cam.y, "height": cam.height, "yaw": cam.yaw, **(cam.model or {}),
            "aspect": img.shape[1] / img.shape[0]}  # fmt: skip
    p = Pose(**{**base, **json.loads(args.pose)})
    out = render(img, p, plan)
    path = Path(args.out or f"/tmp/pose_{args.camera}.jpg")
    cv2.imwrite(str(path), out)
    print(path, p.model_dump())


if __name__ == "__main__":
    main()
