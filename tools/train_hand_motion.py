"""Qo'l uchrashuvi harakatidan hukm (`app/logic/handmotion.py`) og'irliklarini o'qitish.

    uv run python -m tools.train_hand_motion --cvgrok /home/ai/Desktop/cv_grok          # hisobot
    uv run python -m tools.train_hand_motion --cvgrok /home/ai/Desktop/cv_grok --save   # saqlash

Namunalar ("pul berish" va "qo'l berish" belgilari, `label_samples`):
1. kassa-v2 ning o'z hodisalari: 2-bosqich `stage2_result.motion` da belgilarni saqlaydi;
2. cv_grok dan olingan rasmlar (`meta.source = cv_grok`): uchrashuv vaqti saqlanmagan, shuning
   uchun cv_grok yozuvidan (perception log, kadr sayin 65 nuqta) topiladi: belgilangan rasmdagi
   sariq to'rtburchak (`*_moment.marked.jpg` va asl rasm farqi) qo'llar uchrashgan joy, sessiya
   oralig'i klip fayli vaqti va davomiyligidan; shu oraliqda to'rtburchak ichida ikki odam
   bilaklari eng yaqin kelgan kadr uchrashuv hisoblanadi. cv_grok fayllari faqat o'qiladi.
Kesishgan tekshiruv (5 bo'lak) aniqlik, qamrov va chegaralar bo'yicha natijani ko'rsatadi.
"""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
from collections import defaultdict
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from app.logic import handmotion as hm

LABELS = {"pul_berish": 1, "qol_berish": 0}
BOX_GROW = 1.5
MAX_GAP = 1.0  # topilgan juftning bilaklari shundan yaqin bo'lsin (yelka eniga nisbatan)


def marked_box(moment: Path) -> tuple[float, float, float, float] | None:
    """Belgilangan nusxadagi to'rtburchak (kadr ulushida)."""
    mk = moment.with_name(moment.stem + ".marked.jpg")
    a, b = cv2.imread(str(moment)), cv2.imread(str(mk))
    if a is None or b is None or a.shape != b.shape:
        return None
    diff = cv2.absdiff(a, b).max(axis=2) > 60
    ys, xs = np.nonzero(diff)
    if len(xs) < 20:
        return None
    h, w = diff.shape
    return xs.min() / w, ys.min() / h, xs.max() / w, ys.max() / h


def clip_window(session_dir: Path) -> tuple[float, float] | None:
    clip = next((session_dir / n for n in ("k1.mp4", "side.mp4", "k2.mp4")
                 if (session_dir / n).is_file()), None)  # fmt: skip
    if clip is None:
        return None
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                          "csv=p=0", str(clip)], capture_output=True, text=True)  # fmt: skip
    try:
        dur = float(out.stdout.strip())
    except ValueError:
        return None
    end = clip.stat().st_mtime
    return end - dur - 900, end + 60


@lru_cache(maxsize=256)
def minute(path: str) -> list[tuple[float, list, list]]:
    """Bir daqiqalik yozuv: (vaqt, [(trek, nuqtalar 17x3)], [eni, bo'yi])."""
    opener = gzip.open if path.endswith(".gz") else open
    out = []
    with opener(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            people = [(p.get("id"), np.asarray(p["kp"][:17], float)) for p in r.get("people", [])
                      if p.get("id") is not None and len(p.get("kp", [])) >= 17]  # fmt: skip
            out.append((float(r["tc"]), people, r.get("wh") or [3840, 2160]))
    return out


def plog_frames(root: Path, task: str, side: str, start: float, end: float) -> list:
    d = root / ".run" / "kassa" / "plog" / task / side
    frames = []
    t = int(start // 60) * 60
    while t <= end:
        name = datetime.fromtimestamp(t, UTC).strftime("%Y%m%d-%H%M")
        for p in (d / f"{name}.jsonl.gz", d / f"{name}.jsonl"):
            if p.is_file():
                frames += [f for f in minute(str(p)) if start <= f[0] <= end]
                break
        t += 60
    return frames


def _near(k: np.ndarray, i: int, box: tuple[float, float, float, float]) -> bool:
    cx, cy, hw, hh = box
    return k[i, 2] >= hm.KP_THR and abs(k[i, 0] - cx) <= hw and abs(k[i, 1] - cy) <= hh


def locate(frames: list, box) -> tuple[float, tuple[int, int]] | None:
    """To'rtburchak ichida ikki odam bilaklari eng yaqin kelgan kadr: (vaqt, juft)."""
    best = None
    for ts, people, wh in frames:
        w, h = wh
        cx, cy = (box[0] + box[2]) / 2 * w, (box[1] + box[3]) / 2 * h
        hw, hh = (box[2] - box[0]) / 2 * w * BOX_GROW, (box[3] - box[1]) / 2 * h * BOX_GROW

        box_px = (cx, cy, hw, hh)
        inside = [(tid, k) for tid, k in people
                  if _near(k, hm.L_WR, box_px) or _near(k, hm.R_WR, box_px)]  # fmt: skip
        for x in range(len(inside)):
            for y in range(x + 1, len(inside)):
                c = hm._closest(inside[x][1], inside[y][1])
                if c is not None and (best is None or c[0] < best[0]):
                    best = (c[0], ts, (inside[x][0], inside[y][0]))
    if best is None or best[0] > MAX_GAP:
        return None
    return best[1], best[2]


def cvgrok_samples(db, root: Path) -> list[tuple[dict, int, str]]:
    from sqlalchemy import select

    from app.storage.models import LabelSample

    wanted = (LabelSample.kind == "hand", LabelSample.label.in_(list(LABELS)))
    rows = db.scalars(select(LabelSample).where(*wanted)).all()
    out, why = [], defaultdict(int)
    for r in rows:
        m = r.meta or {}
        if m.get("source") != "cv_grok":
            continue
        dirs = list((root / "recordings" / "kassa").glob(f"*/*/*/*/{m.get('session')}"))
        if not dirs:
            why["sessiya papkasi yo'q"] += 1
            continue
        sdir, task = dirs[0], dirs[0].parts[-5]
        moment = sdir / "pictures" / f"{m.get('meet')}_{m.get('side')}_moment.jpg"
        box = marked_box(moment) if moment.is_file() else None
        win = clip_window(sdir)
        if box is None or win is None:
            why["rasm yoki klip yo'q"] += 1
            continue
        frames = plog_frames(root, task, m["side"], *win)
        if not frames:
            why["yozuv (plog) yo'q"] += 1
            continue
        found = locate(frames, box)
        if found is None:
            why["uchrashuv topilmadi"] += 1
            continue
        at, pair = found
        fr = [(ts, [(tid, None, k) for tid, k in people]) for ts, people, _ in frames
              if abs(ts - at) <= 3]  # fmt: skip
        f = hm.features(fr, at - 0.5, at + 0.5, pair)
        if f is None:
            why["belgi hisoblanmadi"] += 1
            continue
        out.append((f, LABELS[r.label], f"cv_grok:{r.id}"))
    print("cv_grok:", len(out), "namuna;", dict(why))
    return out


def own_samples(db) -> list[tuple[dict, int, str]]:
    from sqlalchemy import select

    from app.storage.models import Event, LabelSample

    out = []
    rows = db.execute(select(LabelSample.label, Event.stage2_result, Event.id)
                      .join(Event, Event.id == LabelSample.event_id)
                      .where(LabelSample.label.in_(list(LABELS)))).all()  # fmt: skip
    for label, s2, eid in rows:
        f = (s2 or {}).get("motion")
        if f and all(k in f for k in hm.FEATURES):
            out.append((f, LABELS[label], f"event:{eid}"))
    print("kassa-v2:", len(out), "namuna")
    return out


def crossval(x: np.ndarray, y: np.ndarray, folds: int = 5, seed: int = 0) -> np.ndarray:
    idx = np.random.default_rng(seed).permutation(len(y))
    p = np.zeros(len(y))
    for k in range(folds):
        test = idx[k::folds]
        train = np.setdiff1d(idx, test)
        w = hm.fit(x[train], y[train])
        p[test] = [w.p_money(dict(zip(hm.FEATURES, row, strict=True))) for row in x[test]]
    return p


def report(p: np.ndarray, y: np.ndarray) -> float:
    acc = float(((p >= 0.5) == y).mean())
    print(
        f"aniqlik (0.5 chegara): {acc:.1%}  (pul {int(y.sum())}, qo'l berish {int((1 - y).sum())})"
    )
    for hi, lo in ((0.7, 0.3), (0.8, 0.2), (0.9, 0.1)):
        money, shake = p >= hi, p <= lo
        mp = float(y[money].mean()) if money.any() else float("nan")
        sp = float((1 - y[shake]).mean()) if shake.any() else float("nan")
        print(
            f"  chegara {hi}/{lo}: pul {money.sum()} ta (to'g'ri {mp:.0%}), qo'l berish "
            f"{shake.sum()} ta (to'g'ri {sp:.0%}), noaniq {(~money & ~shake).sum()}"
        )
    return acc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cvgrok", type=Path, help="cv_grok loyihasi papkasi (faqat o'qiladi)")
    ap.add_argument("--save", action="store_true", help="og'irliklarni sozlamalarga yozish")
    args = ap.parse_args()
    from app.storage.db import SessionLocal
    from app.storage.settings import put_setting

    with SessionLocal() as db:
        data = own_samples(db) + (cvgrok_samples(db, args.cvgrok) if args.cvgrok else [])
        if len(data) < 20 or len({d[1] for d in data}) < 2:
            print("namuna yetarli emas")
            return
        x = np.array([[d[0][k] for k in hm.FEATURES] for d in data], float)
        y = np.array([d[1] for d in data], float)
        for k, col in zip(hm.FEATURES, x.T, strict=True):
            print(
                f"  {k:12s} pul {col[y == 1].mean():6.2f}   qo'l berish {col[y == 0].mean():6.2f}"
            )
        acc = report(crossval(x, y), y)
        w = hm.fit(x, y)
        w.accuracy = round(acc, 3)
        print("og'irliklar:", dict(zip(hm.FEATURES, np.round(w.coef, 2), strict=True)))
        if args.save:
            put_setting(db, hm.SETTINGS_KEY, w)
            db.commit()
            print("saqlandi:", hm.SETTINGS_KEY)


if __name__ == "__main__":
    main()
