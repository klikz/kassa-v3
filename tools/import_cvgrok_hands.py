"""cv_grok loyihasidagi qo'l uchrashuvi rasmlaridan belgilash namunalari (faqat o'qiladi).

    uv run python -m tools.import_cvgrok_hands <cv_grok>/recordings/kassa --limit 30 --preview DIR
    uv run python -m tools.import_cvgrok_hands <cv_grok>/recordings/kassa            # bazaga

Har uchrashuv rasmi (`*_moment.jpg`) uchun:
1. hozirgi odam va poza modellari bilan odamlar topiladi;
2. saralash: ikki har xil odamning bilaklari bir-biriga yaqin bo'lishi va (rasmning belgilangan
   nusxasi bo'lsa) shu joy sariq to'rtburchak ichida bo'lishi shart - aks holda olinmaydi;
3. sessiya klipidan o'sha kadr topilib, 0.4 s oldingi va keyingi kadrlar olinadi;
4. `app/logic/handfeat.py` formatida namuna (konturli rasm va model kirishi) `label_samples` ga
   belgisiz qo'shiladi (`meta.source = cv_grok`). Eski belgilar ishlatilmaydi.
Qayta ishga tushirilsa qo'shilganlari o'tkazib yuboriladi.
"""

from __future__ import annotations

import argparse
import random
import subprocess
import uuid
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from app.logic import handfeat as hf

SOURCE = "cv_grok"
MAX_DIST = 1.2  # belgisiz rasmda eng yaqin qo'llar masofasi / yelka eni
BOX_DIST = 2.0  # belgilangan joyga bitta qo'l tushganda ikkinchisi shundan uzoq bo'lmasin
SMALL_BOX = 0.2  # kattaroq to'rtburchak - stol maydoni belgisi, qo'l uchrashuvi emas
WIDE_DIST = 0.9
BOX_GROW = 1.4  # belgilangan to'rtburchakka zaxira
MATCH_MIN = 0.93  # rasm va klip kadri o'xshashligi
THUMB = (320, 180)
MATCH_FPS = 10
SIDES = ("cashier", "customer")


def camera_of(width: int, height: int) -> str:
    """16:9 - kassirga qaratilgan kamera, 1.768 - mijoz yuzi kamerasi."""
    return "cam-k1-cashier" if abs(width / height - 16 / 9) < 0.004 else "cam-k1-customer"


def mark_box(plain: np.ndarray, marked: np.ndarray) -> tuple[float, float, float, float] | None:
    """Belgilangan nusxadagi sariq to'rtburchak (nisbiy x1, y1, x2, y2)."""
    if marked is None or marked.shape != plain.shape:
        return None
    changed = cv2.absdiff(marked, plain).max(axis=2) > 60
    b, g, r = (marked[..., i].astype(int) for i in range(3))
    yellow = changed & (r > 170) & (g > 130) & (b < 120)
    ys, xs = np.nonzero(yellow)
    if len(xs) < 50:
        return None
    h, w = plain.shape[:2]
    x1, x2 = np.percentile(xs, [0.5, 99.5])
    y1, y2 = np.percentile(ys, [0.5, 99.5])
    return float(x1 / w), float(y1 / h), float(x2 / w), float(y2 / h)


def hand_points(kps: np.ndarray) -> list[np.ndarray]:
    """Bilaklar va barmoq tomonga davomi (kaft)."""
    out = []
    for e, w in ((7, 9), (8, 10)):
        if kps[w, 2] < hf.KP_THR:
            continue
        out.append(kps[w, :2])
        if kps[e, 2] >= hf.KP_THR:
            out.append(kps[w, :2] + 0.35 * (kps[w, :2] - kps[e, :2]))
    return out


def choose_pair(people: list[np.ndarray], box=None) -> tuple[int, int, float] | None:
    """Qo'l hodisasidagi ikki har xil odam (nuqtalar nisbiy (17, 3)) yoki None.

    Kichik belgilangan joy bo'lsa: ikkalasining qo'li shu joyda, yoki birining qo'li joyda va
    ikkinchisining qo'li unga `BOX_DIST` gacha yaqin. Belgi yo'q (yoki katta) bo'lsa faqat
    qo'llar o'zaro yaqinligi."""
    small = box is not None and max(box[2] - box[0], box[3] - box[1]) <= SMALL_BOX
    if small:
        center = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
        half = np.array([box[2] - box[0], box[3] - box[1]]) / 2 * BOX_GROW
    limit = MAX_DIST if box is None else WIDE_DIST
    best = None  # (nechta odam qo'li joyda, -masofa, i, j)
    for i, a in enumerate(people):
        for j in range(i + 1, len(people)):
            b = people[j]
            ha, hb = hand_points(a), hand_points(b)
            if not ha or not hb:
                continue
            scale = max(hf._shoulder(a), hf._shoulder(b), 1e-3)
            d = min(float(np.linalg.norm(p - q)) for p in ha for q in hb) / scale
            inside = 0
            if small:
                inside = sum(any((np.abs(p - center) <= half).all() for p in h) for h in (ha, hb))
                ok = inside == 2 or (inside == 1 and d <= BOX_DIST)
            else:
                ok = d <= limit
            if ok and (best is None or (inside, -d) > best[:2]):
                best = (inside, -d, i, j)
    return None if best is None else (best[2], best[3], -best[1])


def follow(people: list[np.ndarray], target: np.ndarray, taken: set[int]) -> int | None:
    """Qo'shni kadrdagi o'sha odam: yelka-son markazi eng yaqini."""

    def center(k):
        pts = k[[5, 6, 11, 12]]
        good = pts[pts[:, 2] >= hf.KP_THR]
        return good[:, :2].mean(0) if len(good) else k[k[:, 2] >= hf.KP_THR][:, :2].mean(0)

    want, best = center(target), None
    for i, k in enumerate(people):
        if i in taken or not (k[:, 2] >= hf.KP_THR).any():
            continue
        d = float(np.linalg.norm(center(k) - want))
        if d < 0.12 and (best is None or d < best[1]):
            best = (i, d)
    return None if best is None else best[0]


def _thumb(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(cv2.resize(img, THUMB, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    v = g.astype(np.float32).ravel()
    v -= v.mean()
    return v / (np.linalg.norm(v) + 1e-6)


def clip_thumbs(clip: Path) -> np.ndarray:
    """Klip kadrlari kichraytirilgan holda (sekundiga `MATCH_FPS` ta)."""
    w, h = THUMB
    cmd = ["ffmpeg", "-loglevel", "error", "-hwaccel", "auto", "-i", str(clip), "-vf",
           f"fps={MATCH_FPS},scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-"]  # fmt: skip
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    out = []
    while (raw := p.stdout.read(w * h * 3)) and len(raw) == w * h * 3:
        out.append(_thumb(np.frombuffer(raw, np.uint8).reshape(h, w, 3)))
    p.wait()
    return np.stack(out) if out else np.zeros((0, w * h), np.float32)


def grab(clip: Path, t: float, size: tuple[int, int]) -> np.ndarray | None:
    cmd = ["ffmpeg", "-loglevel", "error", "-hwaccel", "auto", "-ss", f"{max(t, 0):.3f}", "-i",
           str(clip), "-frames:v", "1", "-vf", f"scale={size[0]}:{size[1]}", "-f", "rawvideo",
           "-pix_fmt", "bgr24", "-"]  # fmt: skip
    raw = subprocess.run(cmd, capture_output=True, timeout=60).stdout
    if len(raw) != size[0] * size[1] * 3:
        return None
    return np.frombuffer(raw, np.uint8).reshape(size[1], size[0], 3)


def clip_for(session: Path, camera: str) -> Path | None:
    """Sessiya klipi (k1/k2) shu kameraniki: o'lcham nisbati bo'yicha."""
    for name in ("k1.mp4", "k2.mp4"):
        p = session / name
        if not p.is_file():
            continue
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height", "-of", "csv=p=0", str(p)],
                           capture_output=True, text=True)  # fmt: skip
        try:
            w, h = (int(x) for x in r.stdout.strip().split(",")[:2])
        except ValueError:
            continue
        if camera_of(w, h) == camera:
            return p
    return None


class Poses:
    def __init__(self) -> None:
        from app.vision import registry
        from app.vision.models import RTMPose, YoloxDetector

        reg = registry.load()
        self.det = YoloxDetector(registry.active_file("detector", reg), use_trt=False)
        self.pose = RTMPose(registry.active_file("pose", reg), use_trt=False)

    def __call__(self, img: np.ndarray) -> list[np.ndarray]:
        """Odamlar nuqtalari kadrga nisbiy."""
        kps = self.pose([img], self.det([img]))[0]
        h, w = img.shape[:2]
        return [k / np.array([w, h, 1], np.float32) for k in kps]


def desk_geometry() -> dict:
    """Rol (kassir/mijoz) uchun hozirgi stol zonalari."""
    from sqlalchemy import select

    from app.logic.deskgeom import DeskGeometry
    from app.storage.db import SessionLocal
    from app.storage.models import Zone

    with SessionLocal() as db:
        zones = defaultdict(list)
        for z in db.scalars(select(Zone).order_by(Zone.auto.desc(), Zone.id)):
            zones[z.camera_id].append({"purpose": z.purpose, "points": z.points, "auto": z.auto})
    return {c: DeskGeometry.from_zones(v) for c, v in zones.items()}


def role_of(kps: np.ndarray, geom) -> str | None:
    pts = kps[[5, 6]]
    good = pts[pts[:, 2] >= hf.KP_THR]
    if geom is None or not len(good):
        return None
    return "cashier" if geom.cashier_depth(good[:, :2].mean(0)) > 0 else "customer"


def existing() -> set[tuple[str, str]]:
    from sqlalchemy import select

    from app.storage.db import SessionLocal
    from app.storage.models import LabelSample

    with SessionLocal() as db:
        metas = db.scalars(select(LabelSample.meta).where(LabelSample.kind == "hand")).all()
    return {(m["meet"], m["side"]) for m in metas if m and m.get("source") == SOURCE}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, help="cv_grok/recordings/kassa")
    ap.add_argument("--limit", type=int, help="nechta uchrashuv (tasodifiy, sinov uchun)")
    ap.add_argument("--preview", type=Path, help="bazaga yozmasdan rasmlarni shu papkaga")
    args = ap.parse_args()

    from app.config import get_settings
    from app.logic.splits import assign
    from app.storage.db import SessionLocal
    from app.storage.models import LabelSample

    meets: dict[tuple[Path, str], dict[str, Path]] = defaultdict(dict)
    for p in sorted(args.root.rglob("*_moment.jpg")):
        meet, side = p.name.split("_")[0], p.name.split("_")[1]
        if side in SIDES:
            meets[(p.parent.parent, meet)][side] = p
    keys = sorted(meets)
    if args.limit:
        keys = sorted(random.Random(1).sample(keys, min(args.limit, len(keys))))
    done = set() if args.preview else existing()
    poses, geoms, stats = Poses(), desk_geometry(), Counter()
    out = args.preview or get_settings().data_dir / "labeling" / "hand" / SOURCE
    out.mkdir(parents=True, exist_ok=True)
    thumbs: dict[Path, np.ndarray] = {}
    last_session = None
    for n, (session, meet) in enumerate(keys, 1):
        if session != last_session:
            thumbs.clear()  # klip kadrlari faqat joriy sessiya uchun xotirada
            last_session = session
        for side, path in sorted(meets[(session, meet)].items()):
            stats["rasm"] += 1
            if (meet, side) in done:
                stats["avval qo'shilgan"] += 1
                continue
            mid = cv2.imread(str(path))
            if mid is None:
                stats["o'qilmadi"] += 1
                continue
            people = poses(mid)
            box = mark_box(mid, cv2.imread(str(path.with_name(path.stem + ".marked.jpg"))))
            pair = choose_pair(people, box)
            if pair is None:
                stats["qo'l hodisasi emas (ikki odam qo'li yaqin emas)"] += 1
                if args.preview:
                    cv2.imwrite(str(out / f"rad-{meet}-{side}.jpg"), cv2.resize(mid, (640, 360)))
                continue
            camera = camera_of(mid.shape[1], mid.shape[0])
            clip = clip_for(session, camera)
            if clip is None:
                stats["klip yo'q"] += 1
                continue
            if clip not in thumbs:
                thumbs[clip] = clip_thumbs(clip)
            if not len(thumbs[clip]):
                stats["klip o'qilmadi"] += 1
                continue
            scores = thumbs[clip] @ _thumb(mid)
            i = int(scores.argmax())
            if scores[i] < MATCH_MIN:
                stats["kadr klipda topilmadi"] += 1
                continue
            t = i / MATCH_FPS
            size = (mid.shape[1], mid.shape[0])
            a, b, dist = pair
            geom = geoms.get(camera)
            roles = {1: role_of(people[a], geom), 2: role_of(people[b], geom)}
            frames = []
            for off in hf.OFFSETS_S:
                img = mid if off == 0 else grab(clip, t + off, size)
                if img is None:
                    break
                found = people if off == 0 else poses(img)
                persons, taken = [], set()
                for tid, src in ((1, a), (2, b)):
                    j = src if off == 0 else follow(found, people[src], taken)
                    if j is not None:
                        taken.add(j)
                        persons.append((tid, roles[tid], found[j]))
                frames.append((t + off, img, persons))
            if len(frames) != hf.N_FRAMES:
                stats["qo'shni kadr yo'q"] += 1
                continue
            info = hf.pick_pair([frames[1]])
            idx = list(range(hf.N_FRAMES))
            image = hf.annotate(frames, info, idx)
            crops = hf.crops(frames, info, idx)
            stats["olindi"] += 1
            if args.preview:
                cv2.imwrite(str(out / f"ok-{meet}-{side}.jpg"), image)
                continue
            name = uuid.uuid4().hex[:12]
            img_path, data_path = out / f"{name}.jpg", out / f"{name}.npz"
            cv2.imwrite(str(img_path), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
            np.savez_compressed(data_path, crops=crops)
            with SessionLocal() as db:
                db.add(LabelSample(
                    kind="hand", camera_id=camera,
                    at=datetime.fromtimestamp(path.stat().st_mtime, UTC),
                    image_path=str(img_path), data_path=str(data_path),
                    split=assign(f"cvgrok-{session.name}"),
                    meta={"source": SOURCE, "session": session.name, "meet": meet, "side": side,
                          "dist": round(dist, 3), "match": round(float(scores[i]), 3),
                          "roles": [roles[1], roles[2]]},
                ))  # fmt: skip
                db.commit()
        if n % 25 == 0:
            print(f"{n}/{len(keys)} uchrashuv: {dict(stats)}", flush=True)
    print(dict(stats))


if __name__ == "__main__":
    main()
