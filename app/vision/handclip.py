"""V-JEPA 2.1 asosidagi qo'l uchrashuvi modeli (`desk` jarayonida, ONNX Runtime, torch'siz).

Ikki fayl: muzlatilgan tayanch (`handclip_backbone.onnx`, `train/vjepa_export.py`) va
o'qitilgan qatlam (reyestrdagi `handclip` vazifasi, `train/handclip.py`). Qatlam reyestrda
faollashtirilmaguncha model ishlatilmaydi: u faqat test to'plamida salomlashishni pul deyish ≤3%
bo'lsa qo'shiladi.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from app.logic import handclip as hc
from app.logic import handfeat as hf
from app.vision.models import MODELS_DIR, _session

TASK = "handclip"
BACKBONE = MODELS_DIR / "handclip_backbone.onnx"


class HandClipModel:
    def __init__(self, probe: Path, backbone: Path = BACKBONE, use_trt: bool = False) -> None:
        self.name = probe.stem
        self.backbone = _session(backbone, use_trt=use_trt)
        self.probe = _session(probe, use_trt=use_trt)

    def features(self, clip: np.ndarray) -> np.ndarray:
        """(1, tokenlar, D)."""
        sess = self.backbone
        return sess.run(None, {sess.get_inputs()[0].name: hc.to_input(clip)})[0]

    def __call__(self, clip: np.ndarray) -> np.ndarray:
        sess = self.probe
        x = self.features(clip).astype(np.float32)
        logits = sess.run(None, {sess.get_inputs()[0].name: x})[0]
        return hf.softmax(logits)[0]


def load_active() -> HandClipModel | None:
    """Reyestrda faollashtirilgan model; bo'lmasa None (judge bilan ishlanadi)."""
    from app.vision import registry

    reg = registry.load()
    name = (reg.get(TASK) or {}).get("active")
    if not name or not (MODELS_DIR / name).is_file() or not BACKBONE.is_file():
        return None
    try:
        model = HandClipModel(MODELS_DIR / name)
    except Exception as e:  # noqa: BLE001 - model yuklanmasa hodisalar baribir yoziladi
        logger.error("handclip modeli yuklanmadi: {}", e)
        return None
    logger.info("Qo'l uchrashuvi modeli: {}", name)
    return model


def judge_clips(model: HandClipModel, clips: list[np.ndarray]) -> dict[str, Any]:
    """Uchrashuvning ikki kamera kesimlari bo'yicha hukm (hodisaga yoziladi)."""
    v = hc.decide([model(c) for c in clips])
    return {"label": v.label, "probs": v.probs, "model": model.name, "views": len(clips)}
