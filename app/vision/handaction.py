"""Qo'l harakati: pul berdi / so'rashdi / boshqa narsa (rasm bo'yicha model) va 2-bosqich.

Model (`train.hand_image`) ONNX: `frames` (N, 3*N_FRAMES, SIZE, SIZE) -> `action` (N, sinflar)
logitlari; metadata `classes`, `size`. Kirish - kontakt atrofidan 3 kadr kesmasi
(`app/logic/handfeat.py`, admin belgilagan rasm namunalari bilan bir xil).

Qo'l kontakti hodisasida har kassa kamerasidan kesma olinadi, ehtimolliklar o'rtachalanadi:
- `pul_berish` -> `money_transfer`, `qol_berish` -> `handshake`, `boshqa_buyum` ->
  `item_transfer` (holat `changed`, asl tur `stage1_type` da);
- `hodisa_emas` yetarli ishonch bilan -> `rejected`;
- ishonch past -> qo'l kontakti tasdiqlanadi (tur o'zgarmaydi).
Pul detektori (T5.2) bo'lsa: model ikkilanganda pul aniq ko'rinsa `money_transfer`.
Boshqa stol hodisalari qoidalar bo'yicha (`ConsistencyVerifier`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.logic import handfeat as hf

TYPE_OF = {"pul_berish": "money_transfer", "qol_berish": "handshake",
           "boshqa_buyum": "item_transfer"}  # fmt: skip


class HandActionModel:
    def __init__(self, path: Path, use_trt: bool = False):
        from app.vision.models import _session

        self.sess = _session(path, use_trt=use_trt)
        self.name = path.stem
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.classes = meta.get("classes", ",".join(hf.HAND_CLASSES)).split(",")

    def __call__(self, crops: np.ndarray) -> np.ndarray:
        """(N, N_FRAMES, S, S, 3) uint8 kesmalar -> (N, sinflar) ehtimolliklar."""
        (a,) = self.sess.run(["action"], {"frames": hf.to_input(crops)})
        return hf.softmax(a)


def window_frames(history: list[tuple[float, bytes, dict]], start: float, end: float
                  ) -> list[hf.FrameItem]:  # fmt: skip
    """Bufer (JPEG) -> kadrlar; kontakt atrofidagi oyna (oldin/keyin kadrlari uchun zaxira)."""
    out = []
    for ts, jpg, info in history:
        if not start - 0.6 <= ts <= end + 0.6:
            continue
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        out.append((ts, img, info.get("people", [])))
    return out


class HandActionVerifier:
    """`Verifier`: qo'l kontaktida model, boshqa hodisalarda `fallback`."""

    def __init__(
        self,
        model: HandActionModel,
        money: Any | None = None,
        fallback: Any = None,
        min_conf: float = 0.5,
        reject_conf: float = 0.6,
        money_conf: float = 0.6,
    ):
        from app.vision.deskstage import ConsistencyVerifier

        self.model = model
        self.money = money
        self.fallback = fallback or ConsistencyVerifier()
        self.min_conf, self.reject_conf, self.money_conf = min_conf, reject_conf, money_conf
        self.desks: dict[str, np.ndarray] = {}
        self.name = model.name + (f"+{money.name}" if money is not None else "")

    def set_geometry(self, desks: dict[str, np.ndarray]) -> None:
        self.desks = desks

    def verify(self, ev, history, cfg) -> dict[str, Any]:
        base = self.fallback.verify(ev, history, cfg)
        if ev.kind != "hand_contact":
            return base
        probs, used, frames_by_cam = [], [], {}
        for cam, hist in history.items():
            frames = window_frames(hist, ev.start, ev.end)
            if len(frames) < 2:
                continue
            frames_by_cam[cam] = [f[1] for f in frames]
            s = hf.make_sample(frames)
            if s is None:
                continue
            probs.append(self.model(s["crops"][None])[0])
            used.append(cam)
        res: dict[str, Any] = {"consistency": base}
        money = None
        if self.money is not None and frames_by_cam:
            pick = {c: [fs[i] for i in np.linspace(0, len(fs) - 1, 3).round().astype(int)]
                    for c, fs in frames_by_cam.items()}  # fmt: skip
            money = self.money.detect_desk(pick, self.desks)
            res["objects"] = money
        if not probs:
            return {**base, **res, "model": "ma'lumot yetarli emas"}
        p = np.mean(probs, axis=0)
        k = int(np.argmax(p))
        cls, conf = self.model.classes[k], float(p[k])
        res |= {
            "action": cls, "score": round(conf, 3), "cameras_used": used,
            "probs": {c: round(float(v), 3) for c, v in zip(self.model.classes, p, strict=True)},
            "frames": base.get("frames", 0),
        }  # fmt: skip
        money_score = (money or {}).get("scores", {}).get("pul", 0.0)
        if cls == "hodisa_emas" and conf >= self.reject_conf and money_score < self.money_conf:
            return {**res, "verdict": "rejected", "reason": "uzatish yo'q (model)"}
        if cls in TYPE_OF and conf >= self.min_conf:
            return {**res, "verdict": "confirmed", "type": TYPE_OF[cls]}
        if money_score >= self.money_conf and cls != "qol_berish":
            return {**res, "verdict": "confirmed", "type": "money_transfer",
                    "reason": "pul detektori"}  # fmt: skip
        return {**res, "verdict": "confirmed"}


def load_verifier(reg: dict[str, Any] | None = None, use_trt: bool = False):
    """Reyestrda faol qo'l harakati modeli bo'lsa `HandActionVerifier`, aks holda None."""
    from loguru import logger

    from app.vision import registry
    from app.vision.moneydet import MoneyDetector

    def file(task: str) -> Path | None:
        try:
            p = registry.active_file(task, reg)
        except KeyError:
            return None
        return p if p.is_file() else None

    money = None
    if (mp := file("money_detector")) is not None:
        money = MoneyDetector(mp, use_trt=use_trt)
    if (hp := file("hand_action")) is None:
        if money is not None:
            logger.info("pul detektori bor, qo'l harakati modeli yo'q: 2-bosqich faqat qoidalar")
        return None
    return HandActionVerifier(HandActionModel(hp, use_trt=use_trt), money)
