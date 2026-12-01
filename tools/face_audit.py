"""Yuz galereyasini tekshirish (faqat o'qiydi).

    uv run python -m tools.face_audit
    uv run python -m tools.face_audit --sheet data/faces_check      # yaroqsizlar rasm varag'i
    uv run python -m tools.face_audit --delete 12,15 --backup FILE  # tanlanganlarni o'chirish

1) Chegara jadvali: har vektor o'z shaxsining boshqa (10 s dan uzoq olingan) vektorlariga va
   begona shaxslarga solishtiriladi: qancha o'z odami o'tadi, qancha begona qabul qilinadi.
   Belgilar bazadagi taqsimotdan olinadi, shuning uchun natija taxminiy.
2) Shubhali rasmlar: o'z shaxsiga o'xshamaydigan yoki boshqa shaxsga juda o'xshaydigan vektorlar.
   Ularni panelda shaxs sahifasida ko'rib o'chirish mumkin.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from app.logic.faces import TOP_K, normalize

THRESHOLDS = (0.35, 0.38, 0.40, 0.42, 0.45, 0.48, 0.50, 0.55)
OWN_MIN = 0.30


def scores(vectors: np.ndarray, persons: np.ndarray, times: np.ndarray, gap_s: float = 10.0):
    """(i, shaxs, ball, o'zinikimi): ball = shaxsning eng yaqin TOP_K vektori o'rtachasi."""
    sim = vectors @ vectors.T
    for i in range(len(vectors)):
        for p in np.unique(persons):
            own = p == persons[i]
            m = persons == p
            if own:
                m = m & (np.abs(times - times[i]) > gap_s)
            m[i] = False
            if m.sum() >= TOP_K:
                yield i, int(p), float(np.sort(sim[i][m])[-TOP_K:].mean()), bool(own)


def sheet(items: list[tuple[str, np.ndarray]], out, cols: int = 10) -> None:
    """Yozuvli kichik rasmlar varag'i."""
    import cv2

    tiles = []
    for text, img in items:
        t = cv2.copyMakeBorder(cv2.resize(img, (140, 140)), 0, 22, 0, 0, 0)
        cv2.putText(t, text, (2, 156), 0, 0.45, (255, 255, 255), 1)
        tiles.append(t)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(out), np.vstack(rows))


def check_quality(folder) -> None:
    """Saqlangan yuzlarni sifat chegarasi bilan tekshiradi (faqat o'qiydi)."""
    from collections import Counter

    import cv2
    from sqlalchemy import select

    from app.storage.db import SessionLocal
    from app.storage.faces import load_face_settings
    from app.storage.models import FaceEmbedding, Person
    from app.vision.face2 import AuraFace

    model = AuraFace()
    with SessionLocal() as db:
        cfg = load_face_settings(db)
        names = {p.id: p.name for p in db.scalars(select(Person))}
        faces = db.scalars(select(FaceEmbedding).order_by(FaceEmbedding.id)).all()
    scored = []
    for f in faces:
        img = cv2.imread(f.image_path) if f.image_path else None
        if img is not None and img.shape[:2] == (112, 112):
            scored.append((model.embed(img)[1], f.id, f.person_id, f.source, img))
    bad = sorted((s for s in scored if s[0] < cfg.min_norm), key=lambda s: s[0])
    print(f"{len(scored)} yuz, yaroqsiz (<{cfg.min_norm:g}): {len(bad)}")
    total = Counter(s[2] for s in scored)
    for pid, n in Counter(s[2] for s in bad).most_common():
        ids = ",".join(str(s[1]) for s in bad if s[2] == pid)
        print(f"  {names.get(pid, pid)}: {n} / {total[pid]}  ids {ids}")
    print("barcha id:", ",".join(str(s[1]) for s in bad))
    if bad:
        folder.mkdir(parents=True, exist_ok=True)
        items = [(f"{s[1]} p{s[2]} n{s[0]:.1f}", s[4]) for s in bad]
        sheet(items, folder / "yaroqsiz.jpg")
        edge = sorted((s for s in scored if s[0] >= cfg.min_norm), key=lambda s: s[0])[:40]
        sheet([(f"{s[1]} p{s[2]} n{s[0]:.1f}", s[4]) for s in edge], folder / "chegarada.jpg")
        print("rasmlar:", folder)


def delete_faces(ids: list[int], backup) -> None:
    """Tanlangan yuzlarni o'chiradi; avval yozuvlar va rasmlar `backup` ga saqlanadi."""
    import tarfile

    import redis
    from sqlalchemy import select

    from app.config import get_settings
    from app.storage import faces as repo
    from app.storage.db import SessionLocal
    from app.storage.models import FaceEmbedding

    with SessionLocal() as db:
        rows = db.scalars(select(FaceEmbedding).where(FaceEmbedding.id.in_(ids))).all()
        dump = [{c.name: getattr(f, c.name) for c in FaceEmbedding.__table__.columns} for f in rows]
        for d in dump:
            for k, v in d.items():
                d[k] = v.hex() if isinstance(v, bytes) else v
        backup.parent.mkdir(parents=True, exist_ok=True)
        meta = backup.with_suffix(".json")
        meta.write_text(json.dumps(dump, default=str, indent=1))
        with tarfile.open(backup, "w:gz") as tar:
            tar.add(meta, arcname="faces.json")
            for f in rows:
                if f.image_path and Path(f.image_path).is_file():
                    tar.add(f.image_path, arcname=f"images/{f.id}.jpg")
        meta.unlink()
        backup.chmod(0o600)
        for f in rows:
            repo.delete_face_file(f)
            db.delete(f)
        db.commit()
    repo.bump_version(redis.Redis.from_url(get_settings().redis_url))
    print(f"o'chirildi: {len(rows)}, zaxira: {backup}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", type=Path, help="yaroqsiz yuzlar varag'i uchun papka")
    ap.add_argument("--delete", help="o'chiriladigan yuz id lari (vergul bilan)")
    ap.add_argument("--backup", type=Path, help="o'chirishdan oldin zaxira fayli (.tar.gz)")
    args = ap.parse_args()
    if args.sheet:
        return check_quality(args.sheet)
    if args.delete:
        if not args.backup:
            ap.error("--delete uchun --backup majburiy")
        return delete_faces([int(x) for x in args.delete.split(",")], args.backup)

    from sqlalchemy import select

    from app.logic.faces import FaceSettings
    from app.storage.db import SessionLocal
    from app.storage.faces import MODEL_NAME, from_bytes, load_face_settings
    from app.storage.models import FaceEmbedding, Person
    from app.vision.face2 import combine

    with SessionLocal() as db:
        cfg: FaceSettings = load_face_settings(db)
        faces = db.scalars(
            select(FaceEmbedding).where(FaceEmbedding.model == MODEL_NAME)
            .order_by(FaceEmbedding.id)
        ).all()  # fmt: skip
        names = {p.id: p.name for p in db.scalars(select(Person))}
    if not faces:
        raise SystemExit("Galereya bo'sh")
    if cfg.ensemble and any(f.vector2 for f in faces):
        faces = [f for f in faces if f.vector2]
        v = np.stack([combine(from_bytes(f.vector), from_bytes(f.vector2)) for f in faces])
        print("SFace + AuraFace")
    else:
        v = np.stack([normalize(from_bytes(f.vector)) for f in faces])
        cfg = cfg.for_mode(False)
        print("SFace")
    persons = np.array([f.person_id for f in faces])
    times = np.array([f.created_at.timestamp() for f in faces])
    rows = list(scores(v, persons, times))
    gen = np.array([s for _, _, s, own in rows if own])
    imp = np.array([s for _, _, s, own in rows if not own])
    print(f"{len(faces)} vektor, {len(np.unique(persons))} shaxs; ovoz chegarasi {cfg.vote:.2f}")
    print(f"solishtirishlar: o'ziniki {len(gen)}, begona {len(imp)}\n")
    print("chegara | o'z odamini tanidi | begonani qabul qildi")
    for t in THRESHOLDS:
        g = f"{(gen >= t).mean():.0%}" if len(gen) else "—"
        i = f"{(imp >= t).mean():.1%} ({(imp >= t).sum()})" if len(imp) else "—"
        print(f"  {t:.2f}  | {g:>17} | {i}")
    print("\nShubhali rasmlar:")
    found = False
    for i, f in enumerate(faces):
        own = [s for j, _, s, o in rows if j == i and o]
        other = max(((s, p) for j, p, s, o in rows if j == i and not o), default=None)
        why = []
        if own and own[0] < OWN_MIN:
            why.append(f"o'z shaxsiga o'xshamaydi ({own[0]:.2f})")
        if other and other[0] >= cfg.vote - 0.05:
            why.append(f"{names.get(other[1], other[1])} ga o'xshaydi ({other[0]:.2f})")
        if why:
            found = True
            print(f"  #{f.id} {names.get(f.person_id, f.person_id)}: {'; '.join(why)}")
    if not found:
        print("  yo'q")


if __name__ == "__main__":
    main()
