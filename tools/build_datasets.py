"""O'qitish to'plamlarini tayyorlash (T5.2, T5.4). Loyiha muhitida ishlaydi (baza faqat
o'qiladi); o'qitishning o'zi alohida muhitda (`deploy/train_env.sh`, `train/`).

Qo'l harakati (pul berdi / so'rashdi / boshqa narsa) uchun to'plam kerak emas: rasmlar
avtomatik olinadi va admin panelda (`/labeling`) belgilaydi, `train.hand_image` bazadan o'qiydi.

    # T5.2: hodisa va sahnalashtirilgan yozuv kliplaridan stol kesimlari (Label Studio uchun)
    uv run python -m tools.build_datasets money-frames --per-clip 6
    # T5.4: bazadagi kiyim namunalari (sessiya = bitta odam) -> re-ID to'plami
    uv run python -m tools.build_datasets reid

Natijalar `data/datasets/` va `data/labeling/money/` da. Bo'linish guruh (hodisa, yozuv,
sessiya) bo'yicha qotirilgan (`app/logic/splits.py`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

FPS = 10.0  # 2-bosqich buferi bilan bir xil
WIDTH = 1280
MONEY_CONFIG = """<View>
  <Image name="image" value="$image" zoom="true"/>
  <RectangleLabels name="objects" toName="image">
    {labels}
  </RectangleLabels>
</View>
"""


def read_frames(
    path: Path, start_s: float = 0.0, end_s: float | None = None, fps: float = FPS,
    width: int = WIDTH,
) -> list[tuple[float, np.ndarray]]:  # fmt: skip
    """Klipdan `fps` kadr/s, eni `width` gacha kichraytirilgan kadrlar (vaqt klip boshidan)."""
    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    out: list[tuple[float, np.ndarray]] = []
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, start_s) * 1000)
    next_t = start_s
    i = int(max(0.0, start_s) * src_fps)
    while True:
        ok, img = cap.read()
        if not ok:
            break
        t = i / src_fps
        i += 1
        if end_s is not None and t > end_s:
            break
        if t + 0.5 / src_fps < next_t:  # teng oraliqli to'r (kadr tezligiga bog'liq siljimaydi)
            continue
        while next_t <= t + 0.5 / src_fps:
            next_t += 1 / fps
        k = min(1.0, width / img.shape[1])
        if k < 1:
            img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        out.append((t, img))
    cap.release()
    return out


def desk_geometries() -> dict[str, Any]:
    """Kamera -> DeskGeometry (bazadagi zonalardan, faqat o'qish)."""
    from sqlalchemy import select

    from app.logic.deskgeom import DeskGeometry
    from app.storage.db import SessionLocal
    from app.storage.models import Zone

    zones: dict[str, list[dict]] = {}
    try:
        with SessionLocal() as db:
            for z in db.scalars(select(Zone)):
                zones.setdefault(z.camera_id, []).append(
                    {"purpose": z.purpose, "points": z.points, "auto": z.auto}
                )
    except Exception as e:  # noqa: BLE001 - bazasiz ham ishlaydi (rollar noma'lum)
        print("ogohlantirish: zonalar o'qilmadi:", e)
    return {c: g for c, zs in zones.items() if (g := DeskGeometry.from_zones(zs)) is not None}


# --- buyruqlar --------------------------------------------------------------------------


def clip_sources(data_dir: Path) -> list[tuple[str, str, Path]]:
    """(guruh, kamera, klip) - sahnalashtirilgan yozuvlar va hodisalar kliplari (bazadan)."""
    from sqlalchemy import select

    from app.storage.db import SessionLocal
    from app.storage.models import Event, StagedTake

    out = []
    with SessionLocal() as db:
        for t in db.scalars(select(StagedTake).where(StagedTake.valid.is_(True))):
            out += [(f"staged-{t.id}", cam, Path(c)) for cam, c in (t.clips or {}).items()]
        for e in db.scalars(select(Event).where(Event.clip_path.is_not(None))):
            clips = (e.data or {}).get("clips") or {e.camera_id: e.clip_path}
            out += [(f"event-{e.id}", cam, Path(c)) for cam, c in clips.items() if c]
    return [(g, cam, c) for g, cam, c in out if c.is_file()]


def cmd_money_frames(args, data_dir: Path) -> None:
    from app.logic.splits import assign
    from app.vision.moneydet import MONEY_CLASSES, desk_crop

    geoms = desk_geometries()
    if not geoms:
        raise SystemExit("Stol zonasi bor kamera yo'q (kalibrovka)")
    out = data_dir / "labeling" / "money"
    (out / "images").mkdir(parents=True, exist_ok=True)
    tasks = []
    for group, cam, clip in clip_sources(data_dir):
        if cam not in geoms:
            continue
        frames = read_frames(clip, fps=2.0)
        if not frames:
            continue
        idx = np.unique(np.linspace(0, len(frames) - 1, args.per_clip).round().astype(int))
        for i in idx:
            crop, _ = desk_crop(frames[i][1], geoms[cam].desk)
            if crop.size == 0:
                continue
            name = f"{clip.stem}_{i:03d}.jpg"
            cv2.imwrite(str(out / "images" / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            tasks.append({"data": {
                "image": f"/data/local-files/?d={(out / 'images' / name).relative_to(data_dir)}",
                "group": group, "split": assign(group), "camera": cam}})  # fmt: skip
    (out / "tasks.json").write_text(json.dumps(tasks, ensure_ascii=False, indent=1))
    labels = "\n    ".join(f'<Label value="{c}"/>' for c in MONEY_CLASSES)
    (out / "labeling_config.xml").write_text(MONEY_CONFIG.format(labels=labels))
    print(f"stol kesimlari: {len(tasks)}; Label Studio: {out / 'tasks.json'}, "
          f"{out / 'labeling_config.xml'}")  # fmt: skip


def cmd_reid(args, data_dir: Path) -> None:
    from sqlalchemy import select

    from app.logic.splits import assign
    from app.storage.db import SessionLocal
    from app.storage.models import AppearanceSample, Camera
    from app.vision import registry

    base = registry.active_file("reid").stem  # adaptersiz (xom) fazo
    with SessionLocal() as db:
        roles = {c.id: c.role.value for c in db.scalars(select(Camera))}
        rows = db.scalars(select(AppearanceSample).where(AppearanceSample.model == base)
                          .order_by(AppearanceSample.id)).all()  # fmt: skip
        vec = [np.frombuffer(r.vector, np.float32) for r in rows]
        sess = [r.session_id for r in rows]
        cams = [r.camera_id or "" for r in rows]
    if not vec:
        raise SystemExit(f"{base} modeli namunalari yo'q")
    sp = [assign(f"reid-{s}") for s in sess]
    out = data_dir / "datasets"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "reid.npz", vectors=np.stack(vec), session=np.array(sess),
                        camera=np.array(cams), role=np.array([roles.get(c, "") for c in cams]),
                        split=np.array(sp), model=base)  # fmt: skip
    cams_of: dict[int, set[str]] = {}
    for s_id, c in zip(sess, cams, strict=True):
        cams_of.setdefault(s_id, set()).add(c)
    n_multi = sum(len(cs) > 1 for cs in cams_of.values())
    print(f"namunalar: {len(vec)}, sessiyalar: {len(set(sess))}, ikki+ kamerada: {n_multi}; "
          f"{out / 'reid.npz'}")  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("money-frames")
    m.add_argument("--per-clip", type=int, default=6)
    sub.add_parser("reid")
    args = ap.parse_args()
    from app.config import get_settings

    data_dir = get_settings().data_dir
    {"money-frames": cmd_money_frames, "reid": cmd_reid}[args.cmd](args, data_dir)


if __name__ == "__main__":
    main()
