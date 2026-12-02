"""Model versiyalari (T5.6): har vazifa uchun faol model fayli, versiyalar tarixi, orqaga qaytarish.

`models/registry.json`:
    {"detector": {"active": "det_yolox_x_humanart_dyn.onnx",
                  "versions": [{"file": ..., "sha256": ..., "added": ..., "metrics": {...},
                                "note": ...}]}, ...}
Reyestr bo'lmasa yoki vazifa unda bo'lmasa standart fayllar ishlatiladi (`DEFAULTS`).
Yangi model faqat sinov ko'rsatkichi (`metrics[key]`) faol modelnikidan yomon bo'lmasa faol
bo'ladi (`--force` bundan mustasno). `vision` ishga tushganda faol versiyalarni oladi va har
hodisaga qaysi model versiyalari ishlatilgani yoziladi. Almashtirish: `tools.models activate`,
keyin `systemctl restart kassa3-vision`.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from app.vision.models import MODELS_DIR

REGISTRY = MODELS_DIR / "registry.json"
DEFAULTS = {
    "detector": "det_yolox_x_humanart_dyn.onnx",
    "pose": "pose_rtmpose_x_body7_384x288.onnx",
    "wholebody": "wholebody_rtmw_l_384x288.onnx",
    "face_detector": "face_yunet_2023mar.onnx",
    "face_recognizer": "face_sface_2021dec.onnx",
    "reid": "reid_youtu_2021nov.onnx",
}
# har vazifa uchun asosiy sinov ko'rsatkichi (katta = yaxshi)
METRIC = {"detector": "map50", "pose": "ap", "face_recognizer": "tar_at_far",
          "reid": "rank1", "reid_adapter": "rank1", "hand_action": "macro_f1",
          "money_detector": "map50", "wholebody": "recall", "handclip": "macro_f1"}  # fmt: skip


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path: Path = REGISTRY) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text())
    return {}


def save(reg: dict[str, Any], path: Path = REGISTRY) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(reg, ensure_ascii=False, indent=2))
    tmp.replace(path)


def active_file(task: str, reg: dict[str, Any] | None = None) -> Path:
    reg = load() if reg is None else reg
    name = (reg.get(task) or {}).get("active") or DEFAULTS.get(task)
    if not name:
        raise KeyError(f"Noma'lum vazifa: {task}")
    return MODELS_DIR / name


def active_versions(reg: dict[str, Any] | None = None) -> dict[str, str]:
    """{vazifa: "fayl@sha12"} — hodisalarga yoziladi."""
    reg = load() if reg is None else reg
    out = {}
    for task in sorted(set(DEFAULTS) | set(reg)):
        try:
            p = active_file(task, reg)
        except KeyError:
            continue
        entry = next((v for v in (reg.get(task) or {}).get("versions", []) if v["file"] == p.name),
                     None)  # fmt: skip
        out[task] = f"{p.name}@{entry['sha256'][:12]}" if entry else p.name
    return out


def add(task: str, file: Path, metrics: dict[str, float] | None = None, note: str = "",
        reg: dict[str, Any] | None = None) -> dict[str, Any]:  # fmt: skip
    reg = load() if reg is None else reg
    if not file.is_file():
        raise FileNotFoundError(file)
    if file.parent.resolve() != MODELS_DIR.resolve():
        raise ValueError(f"Model fayli {MODELS_DIR} ichida bo'lishi kerak")
    t = reg.setdefault(task, {"active": DEFAULTS.get(task), "versions": []})
    t["versions"] = [v for v in t["versions"] if v["file"] != file.name] + [{
        "file": file.name, "sha256": sha256(file), "added": datetime.now().isoformat(),
        "metrics": metrics or {}, "note": note,
    }]  # fmt: skip
    return reg


def activate(task: str, file: str, force: bool = False,
             reg: dict[str, Any] | None = None) -> tuple[dict[str, Any], str]:  # fmt: skip
    """Faollashtirish. Qaytaradi (reyestr, izoh). Ko'rsatkich yomonroq bo'lsa ValueError."""
    reg = load() if reg is None else reg
    t = reg.get(task)
    if not t:
        raise KeyError(f"{task}: reyestrda versiya yo'q (avval `add`)")
    new = next((v for v in t["versions"] if v["file"] == file), None)
    if new is None:
        raise KeyError(f"{task}: {file} reyestrda yo'q")
    if not (MODELS_DIR / file).is_file():
        raise FileNotFoundError(MODELS_DIR / file)
    cur = next((v for v in t["versions"] if v["file"] == t.get("active")), None)
    key = METRIC.get(task)
    msg = "faollashtirildi"
    if cur and key and not force:
        a, b = cur["metrics"].get(key), new["metrics"].get(key)
        if a is not None and (b is None or b < a):
            raise ValueError(f"{key}: yangi {b} < joriy {a} (majburlash uchun --force)")
        msg = f"faollashtirildi ({key}: {a} -> {b})"
    t["previous"] = t.get("active")
    t["active"] = file
    return reg, msg


def rollback(task: str, reg: dict[str, Any] | None = None) -> dict[str, Any]:
    reg = load() if reg is None else reg
    t = reg.get(task) or {}
    if not t.get("previous"):
        raise ValueError(f"{task}: qaytariladigan oldingi versiya yo'q")
    t["active"], t["previous"] = t["previous"], t["active"]
    return reg
