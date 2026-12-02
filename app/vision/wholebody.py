"""RTMW: butun tana nuqtalari (COCO-WholeBody, 133 nuqta), shundan 65 tasi saqlanadi: tana
(0..16), oyoqlar (17..22) va har qo'lda 21 barmoq nuqtasi (chap 23..43, o'ng 44..64).

Birinchi 17 tasi COCO tartibida, shuning uchun RTMPose ishlatadigan joylarga ham to'g'ri keladi.
Asosiy variant 384x288 (qo'l aniqligi 66.3 AP, COCO-WholeBody), zaxira 256x192 (59.8 AP, ~2.2
barobar yengil). Ikkalasi Apache-2.0, kirish o'lchami model faylidan o'qiladi.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from app.vision.models import MODELS_DIR, RTMPose, _session

KEEP = np.array([*range(0, 23), *range(91, 133)])
MODEL_384 = "wholebody_rtmw_l_384x288.onnx"
MODEL_256 = "wholebody_rtmw_l_256x192.onnx"


class Wholebody(RTMPose):
    """`model(kadrlar, ramkalar)` -> har kadr uchun (N, 65, 3): x, y (kadr pikseli), ishonch."""

    def __init__(self, path: Path = MODELS_DIR / MODEL_384, max_batch: int = 16,
                 use_trt: bool = True):  # fmt: skip
        import onnx

        self.name = path.stem
        dims = onnx.load(str(path), load_external_data=False).graph.input[0].type.tensor_type
        h, w = (int(d.dim_value) for d in list(dims.shape.dim)[2:4])
        shape = lambda b: f"{b}x3x{h}x{w}"  # noqa: E731
        self.sess = _session(
            path, use_trt=use_trt, profile={"input": (shape(1), shape(4), shape(max_batch))}
        )
        self.input = self.sess.get_inputs()[0].name
        self.wh = (w, h)
        self.max_batch = max_batch
        self.split = 2.0

    def __call__(self, images, boxes):
        out = super().__call__(images, boxes)
        # odamsiz kadrda asosiy sinf 17 nuqtali bo'sh massiv qaytaradi
        return [k if len(k) else np.zeros((0, len(KEEP), 3), np.float32) for k in out]

    def _decode(self, sx: np.ndarray, sy: np.ndarray, metas) -> np.ndarray:
        out = super()._decode(sx, sy, metas)
        # RTMW ishonchi ikki o'q maksimumi o'rtachasi (dvigatel chegaralari shunga sozlangan)
        out[..., 2] = 0.5 * (sx.max(-1) + sy.max(-1))
        return out[:, KEEP]


def available() -> Path | None:
    """Mavjud model fayli: avval 384x288, bo'lmasa 256x192."""
    paths = (MODELS_DIR / MODEL_384, MODELS_DIR / MODEL_256)
    return next((p for p in paths if p.is_file()), None)
