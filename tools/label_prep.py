"""Belgilash uchun namunalarni tayyorlash (T5.1): Label Studio import fayli va qotirilgan bo'linish.

Manbalar:
- sahnalashtirilgan yozuvlar (`data/staged/manifest.csv`, `tools.staged_export` yaratadi):
  oldindan belgilangan sinf bilan (ssenariy -> sinf);
- operator belgilagan hodisalar kliplari (`/events` da to'g'ri / noto'g'ri): qiyin namunalar
  (T6.3), noto'g'ri belgilanganlari "boshqa" deb taklif qilinadi.

Bo'linish train/val/test (70/15/15) namuna guruhi (sahnalashtirilgan yozuv yoki hodisa)
bo'yicha, bir guruhning hamma kamera kliplari bir to'plamda. Bir marta berilgan bo'linish
`data/labeling/split.json` da saqlanadi va o'zgarmaydi (test to'plami qotirilgan).

    uv run python -m tools.label_prep
    # natija: data/labeling/tasks.json (Label Studio: Import), split.json, labeling_config.xml
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

CLASSES = ["pul_berish", "qol_berish", "boshqa_buyum", "stoldan_olish", "stolga_qoyish",
           "kassir_tomoni", "boshqa", "noaniq"]  # fmt: skip
CONFIG = """<View>
  <Video name="video" value="$video" framerate="25"/>
  <Labels name="action" toName="video">
    {labels}
  </Labels>
  <TimelineLabels name="segments" toName="video">
    {labels}
  </TimelineLabels>
  <Choices name="direction" toName="video" choice="single" showInline="true">
    <Choice value="kassir -> mijoz"/><Choice value="mijoz -> kassir"/><Choice value="aniq emas"/>
  </Choices>
  <TextArea name="note" toName="video" placeholder="Izoh (chegaraviy holat)"/>
</View>
"""


def assign(group: str, split: dict[str, str]) -> str:
    """Barqaror bo'linish: guruh nomi xeshi bo'yicha; avval berilgan bo'lsa o'zgarmaydi."""
    if group in split:
        return split[group]
    h = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 100
    split[group] = "train" if h < 70 else "val" if h < 85 else "test"
    return split[group]


def main() -> None:
    from sqlalchemy import select

    from app.config import get_settings
    from app.storage.db import SessionLocal
    from app.storage.models import Event, EventReview

    data = get_settings().data_dir
    out = data / "labeling"
    out.mkdir(parents=True, exist_ok=True)
    split_file = out / "split.json"
    split: dict[str, str] = json.loads(split_file.read_text()) if split_file.is_file() else {}
    tasks = []
    manifest = data / "staged" / "manifest.csv"
    if manifest.is_file():
        with manifest.open() as f:
            for row in csv.DictReader(f):
                group = f"staged-{row['id']}"
                tasks.append({
                    "data": {"video": f"/data/local-files/?d={Path(row['clip']).relative_to(data)}",
                             "group": group, "split": assign(group, split),
                             "camera": row["camera"], "scenario": row["scenario"]},
                    "predictions": [{"model_version": "ssenariy", "result": [{
                        "from_name": "action", "to_name": "video", "type": "labels",
                        "value": {"labels": [row["label"]]}}]}] if row["label"] in CLASSES else [],
                })  # fmt: skip
    with SessionLocal() as db:
        rows = db.execute(select(Event, EventReview).join(EventReview,
                                                          EventReview.event_id == Event.id)
                          .where(Event.clip_path.is_not(None))).all()  # fmt: skip
        last = {e.id: (e, r) for e, r in rows}
        for e, r in last.values():
            group = f"event-{e.id}"
            for cam, clip in ((e.data or {}).get("clips") or {e.camera_id: e.clip_path}).items():
                if not clip or not Path(clip).is_file():
                    continue
                tasks.append({"data": {
                    "video": f"/data/local-files/?d={Path(clip).relative_to(data)}",
                    "group": group, "split": assign(group, split), "camera": cam,
                    "event_type": e.type.value, "operator": "to'g'ri" if r.correct else "noto'g'ri",
                }})  # fmt: skip
    split_file.write_text(json.dumps(split, indent=1, sort_keys=True))
    (out / "tasks.json").write_text(json.dumps(tasks, ensure_ascii=False, indent=1))
    labels = "\n    ".join(f'<Label value="{c}"/>' for c in CLASSES)
    (out / "labeling_config.xml").write_text(CONFIG.format(labels=labels))
    counts: dict[str, int] = {}
    for t in tasks:
        counts[t["data"]["split"]] = counts.get(t["data"]["split"], 0) + 1
    print(f"vazifalar: {len(tasks)} {counts}; fayllar: {out}")


if __name__ == "__main__":
    main()
