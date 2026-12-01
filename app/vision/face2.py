"""Ikkinchi yuz modeli: AuraFace-v1 (fal, Apache-2.0, ArcFace uslubida, ResNet100, 512 o'lcham).

SFace bilan birga ishlatiladi: umumiy vektor ikkala vektorning ketma-ket ulanmasi (har biri
1/sqrt(2) ga ko'paytirilgan), shuning uchun kosinus = ikki modelning o'rtacha bahosi.
O'lchov (2026-11-30, 282 rasm): yolg'iz AuraFace xira yuzda SFace'dan yomon, birgalikda toza
rasmda yaxshiroq, qiyin sharoitda teng.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from app.vision.models import MODELS_DIR
from app.vision.runtime import providers

MODEL_FILE = MODELS_DIR / "face_auraface_v1.onnx"


def combine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Ikki L2 normallangan vektor -> kosinusi ikkalasining o'rtachasi bo'ladigan bitta vektor."""
    a = a / (np.linalg.norm(a) + 1e-9)
    b = b / (np.linalg.norm(b) + 1e-9)
    return (np.concatenate([a, b]) / np.sqrt(2)).astype(np.float32)


class AuraFace:
    def __init__(self, path: Path = MODEL_FILE) -> None:
        import onnxruntime as ort

        if not path.is_file():
            raise FileNotFoundError(f"Model topilmadi: {path} (tools.prepare_models)")
        so = ort.SessionOptions()
        so.log_severity_level = 3  # chiqish shakli 1x512 deb yozilgan, paket 2 da ogohlantiradi
        self.session = ort.InferenceSession(str(path), so, providers=providers(use_trt=False))
        self.input = self.session.get_inputs()[0].name

    def __call__(self, aligned: np.ndarray) -> np.ndarray:
        """112x112 tekislangan BGR yuz -> (512,) vektor (asl va ko'zgu aksi o'rtachasi)."""
        return self.embed(aligned)[0]

    def embed(self, aligned: np.ndarray) -> tuple[np.ndarray, float]:
        """(vektor, asl rasm vektorining uzunligi). Uzunlik yuz sifatini bildiradi: ensa, quloq,
        qo'l bilan yopilgan yoki xira yuzda qisqa chiqadi."""
        rgb = aligned[:, :, ::-1].astype(np.float32)
        x = np.stack([rgb, rgb[:, ::-1]]).transpose(0, 3, 1, 2)
        out = self.session.run(None, {self.input: np.ascontiguousarray((x - 127.5) / 127.5)})[0]
        v = out.sum(0)
        return (v / (np.linalg.norm(v) + 1e-9)).astype(np.float32), float(np.linalg.norm(out[0]))
