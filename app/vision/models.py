"""Model o'ramlari: odam detektori va tana nuqtalari.

Har model almashtiriladigan interfeys (`Detector`, `PoseModel`) ortida; boshqa nomzod
(RTMDet, D-FINE, RT-DETR, RTMO) shu interfeysni bajarsa, `vision` jarayoni o'zgarmaydi.

Boshlang'ich modellar (litsenziya: Apache-2.0, OpenMMLab):
- `det_yolox_x_humanart.onnx`  - YOLOX-X, odam (Human-Art + COCO), 640x640; NMS dan oldin
  kesilgan (`tools/prepare_models.py`), NMS shu yerda.
- `pose_rtmpose_x_body7_384x288.onnx` - RTMPose-x, 17 nuqta (COCO tartibi), 384x288.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from loguru import logger

from app.vision.runtime import providers

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"

# COCO 17 nuqta
KEYPOINTS = [
    "burun", "chap_ko'z", "o'ng_ko'z", "chap_quloq", "o'ng_quloq",
    "chap_yelka", "o'ng_yelka", "chap_tirsak", "o'ng_tirsak", "chap_bilak", "o'ng_bilak",
    "chap_son", "o'ng_son", "chap_tizza", "o'ng_tizza", "chap_to'piq", "o'ng_to'piq",
]  # fmt: skip
SKELETON = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4),
]  # fmt: skip


class Detector(Protocol):
    name: str

    def __call__(self, images: list[np.ndarray]) -> list[np.ndarray]:
        """Har kadr uchun (N, 5): x1, y1, x2, y2, ishonch (kadr pikselida)."""
        ...


class PoseModel(Protocol):
    name: str

    def __call__(self, images: list[np.ndarray], boxes: list[np.ndarray]) -> list[np.ndarray]:
        """Har kadr uchun (N, 17, 3): x, y, ishonch. Barcha kadrlarning odamlari bitta paketda."""
        ...


def _session(path: Path, *, use_trt: bool = True, profile=None):
    import onnxruntime as ort

    if not path.is_file():
        raise FileNotFoundError(f"Model topilmadi: {path} (docs/ORNATISH.md: modellar)")
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    cache = MODELS_DIR / "trt_cache"
    cache.mkdir(parents=True, exist_ok=True)
    try:
        return ort.InferenceSession(
            str(path), so, providers=providers(True, str(cache), profile=profile, use_trt=use_trt)
        )
    except Exception as e:  # noqa: BLE001 - TensorRT engine qurilmasa CUDA bilan ishlaymiz
        if not use_trt:
            raise
        logger.warning("{}: TensorRT ishlamadi ({}), CUDA ishlatiladi", path.name, str(e)[:200])
        return ort.InferenceSession(str(path), so, providers=providers(use_trt=False))


@dataclass
class Letterbox:
    scale: float


def letterbox(img: np.ndarray, size: int, pad: int = 114) -> tuple[np.ndarray, Letterbox]:
    h, w = img.shape[:2]
    s = min(size / h, size / w)
    nw, nh = round(w * s), round(h * s)
    out = np.full((size, size, 3), pad, np.uint8)
    out[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, Letterbox(s)


def nms(boxes: np.ndarray, scores: np.ndarray, thr: float, iou: float) -> np.ndarray:
    """(N, 4) xyxy + (N,) -> (K, 5), ishonch bo'yicha kamayish tartibida."""
    m = scores >= thr
    b, s = boxes[m], scores[m]
    if not len(s):
        return np.zeros((0, 5), np.float32)
    xywh = np.concatenate([b[:, :2], b[:, 2:] - b[:, :2]], 1)
    idx = cv2.dnn.NMSBoxes(xywh.tolist(), s.tolist(), thr, iou)
    idx = np.asarray(idx, dtype=int).reshape(-1)
    return np.concatenate([b[idx], s[idx, None]], 1).astype(np.float32)


class YoloxDetector:
    """YOLOX: kirish BGR 0..255, chap-yuqoriga joylashgan letterbox; chiqish boxes + scores.

    Paket dinamik (`det_yolox_x_humanart_dyn.onnx`): barcha kameralarning kadrlari bitta
    chaqiriqda (TensorRT profili 1..`max_batch`). Eski (paket 1) fayl ham ishlaydi.
    """

    def __init__(
        self,
        path: Path | None = None,
        score_thr: float = 0.35,
        nms_iou: float = 0.6,
        use_trt: bool = True,
        max_batch: int = 8,
    ):
        if path is None:
            dyn = MODELS_DIR / "det_yolox_x_humanart_dyn.onnx"
            path = dyn if dyn.is_file() else MODELS_DIR / "det_yolox_x_humanart.onnx"
        self.nms_iou = nms_iou
        self.name = path.stem
        import onnx

        dim0 = onnx.load(str(path), load_external_data=False).graph.input[0].type.tensor_type
        self.dynamic = not dim0.shape.dim[0].dim_value
        self.max_batch = max_batch if self.dynamic else 1
        profile = None
        if self.dynamic:
            sh = lambda b: f"{b}x3x640x640"  # noqa: E731
            profile = {"input": (sh(1), sh(3), sh(max_batch))}
        self.sess = _session(path, use_trt=use_trt, profile=profile)
        inp = self.sess.get_inputs()[0]
        self.input = inp.name
        self.size = int(inp.shape[2])
        self.score_thr = score_thr
        from concurrent.futures import ThreadPoolExecutor

        self.pool = ThreadPoolExecutor(4, thread_name_prefix="letterbox")

    def __call__(self, images: list[np.ndarray]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for k in range(0, len(images), self.max_batch):
            part = images[k : k + self.max_batch]
            # letterbox (OpenCV GIL'ni bo'shatadi) kameralar bo'yicha parallel
            res = list(self.pool.map(lambda im: letterbox(im, self.size), part))
            lbs = [lb for _, lb in res]
            blob = np.empty((len(part), 3, self.size, self.size), np.float32)
            for i, (x, _) in enumerate(res):
                blob[i] = x.transpose(2, 0, 1)
            boxes, scores = self.sess.run(None, {self.input: blob})
            for i, (img, lb) in enumerate(zip(part, lbs, strict=True)):
                d = nms(boxes[i], scores[i], self.score_thr, self.nms_iou)
                d[:, :4] /= lb.scale
                h, w = img.shape[:2]
                d[:, [0, 2]] = d[:, [0, 2]].clip(0, w - 1)
                d[:, [1, 3]] = d[:, [1, 3]].clip(0, h - 1)
                out.append(d)
        return out


class RFDETRDetector:
    """RF-DETR (ONNX, Apache-2.0: N/S/M/L o'lchamlari). Kirish RGB, ImageNet me'yori, kadr modelga
    cho'zib keltiriladi; chiqish `dets` (cxcywh, 0..1) va `labels` (sinf logitlari), NMS kerak
    emas. Rasmiy COCO vaznida odam - 1-sinf (siyrak COCO raqamlari)."""

    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)
    PERSON = 1
    DUP_IOU = 0.85  # DETR kamdan-kam bir odamga ikki ramka beradi

    def __init__(self, path: Path, score_thr: float = 0.15, use_trt: bool = True,
                 max_batch: int = 8):  # fmt: skip
        self.name = path.stem
        import onnx

        dims = onnx.load(str(path), load_external_data=False).graph.input[0].type.tensor_type
        n, _c, h, w = (d.dim_value for d in dims.shape.dim)
        self.max_batch = int(n) if n else max_batch
        self.wh = (int(w), int(h))
        shape = lambda b: f"{b}x3x{h}x{w}"  # noqa: E731
        profile = {"input": (shape(1), shape(min(3, max_batch)), shape(max_batch))}
        self.sess = _session(path, use_trt=use_trt, profile=None if n else profile)
        self.input = self.sess.get_inputs()[0].name
        names = [o.name for o in self.sess.get_outputs()]
        self.boxes = next(i for i, x in enumerate(names) if "dets" in x)
        self.logits = next(i for i, x in enumerate(names) if "labels" in x)
        self.score_thr = score_thr

    def __call__(self, images: list[np.ndarray]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for k in range(0, len(images), self.max_batch):
            part = images[k : k + self.max_batch]
            blob = np.stack([self._blob(im) for im in part])
            res = self.sess.run(None, {self.input: blob})
            boxes, logits = res[self.boxes], res[self.logits]
            for i, im in enumerate(part):
                out.append(self._decode(boxes[i], logits[i], im.shape[:2]))
        return out

    def _blob(self, im: np.ndarray) -> np.ndarray:
        x = cv2.resize(im, self.wh, interpolation=cv2.INTER_LINEAR)[..., ::-1]
        return ((x.astype(np.float32) / 255.0 - self.MEAN) / self.STD).transpose(2, 0, 1)

    def _decode(self, boxes: np.ndarray, logits: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
        h, w = hw
        scores = 1.0 / (1.0 + np.exp(-np.clip(logits[:, self.PERSON], -88, 88)))
        cx, cy, bw, bh = boxes.T
        xyxy = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
        xyxy = (xyxy * [w, h, w, h]).astype(np.float32)
        d = nms(xyxy, scores.astype(np.float32), self.score_thr, self.DUP_IOU)
        d[:, [0, 2]] = d[:, [0, 2]].clip(0, w - 1)
        d[:, [1, 3]] = d[:, [1, 3]].clip(0, h - 1)
        return d


def load_detector(path: Path, use_trt: bool = True) -> Detector:
    """Reyestrdagi faol detektor fayli nomidan turi aniqlanadi."""
    if "rfdetr" in path.stem:
        return RFDETRDetector(path, use_trt=use_trt)
    return YoloxDetector(path, use_trt=use_trt)


def box_to_center_scale(box: np.ndarray, aspect: float, padding: float = 1.25):
    x1, y1, x2, y2 = box[:4]
    c = np.array([(x1 + x2) / 2, (y1 + y2) / 2], np.float32)
    w, h = (x2 - x1) * padding, (y2 - y1) * padding
    if w > h * aspect:
        h = w / aspect
    else:
        w = h * aspect
    return c, np.array([w, h], np.float32)


def crop_affine(img: np.ndarray, c: np.ndarray, s: np.ndarray, out_wh: tuple[int, int]):
    ow, oh = out_wh
    m = np.array(
        [[ow / s[0], 0, ow / 2 - c[0] * ow / s[0]], [0, oh / s[1], oh / 2 - c[1] * oh / s[1]]],
        np.float32,
    )
    return cv2.warpAffine(img, m, (ow, oh), flags=cv2.INTER_LINEAR)


class RTMPose:
    """RTMPose (SimCC): har odam kesib olinib 288x384 ga keltiriladi, RGB mean/std."""

    MEAN = np.array([123.675, 116.28, 103.53], np.float32)
    STD = np.array([58.395, 57.12, 57.375], np.float32)

    def __init__(
        self,
        path: Path = MODELS_DIR / "pose_rtmpose_x_body7_384x288.onnx",
        max_batch: int = 32,
        use_trt: bool = True,
    ):
        self.name = path.stem
        inp_h, inp_w = 384, 288
        shape = lambda b: f"{b}x3x{inp_h}x{inp_w}"  # noqa: E731
        self.sess = _session(
            path, use_trt=use_trt, profile={"input": (shape(1), shape(8), shape(max_batch))}
        )
        self.input = self.sess.get_inputs()[0].name
        self.wh = (inp_w, inp_h)
        self.max_batch = max_batch
        self.split = 2.0

    def __call__(self, images: list[np.ndarray], boxes: list[np.ndarray]) -> list[np.ndarray]:
        crops, metas, owner = [], [], []
        for i, (img, bxs) in enumerate(zip(images, boxes, strict=True)):
            for b in bxs:
                c, s = box_to_center_scale(b, self.wh[0] / self.wh[1])
                # avval kesib, keyin faqat kesmani RGB ga (butun kadrni emas)
                crops.append(cv2.cvtColor(crop_affine(img, c, s, self.wh), cv2.COLOR_BGR2RGB))
                metas.append((c, s))
                owner.append(i)
        res = [np.zeros((0, 17, 3), np.float32) for _ in images]
        if not crops:
            return res
        kps_all = []
        for k in range(0, len(crops), self.max_batch):
            part = np.stack(crops[k : k + self.max_batch]).astype(np.float32)
            batch = (part - self.MEAN) / self.STD
            sx, sy = self.sess.run(None, {self.input: batch.transpose(0, 3, 1, 2).copy()})
            kps_all.append(self._decode(sx, sy, metas[k : k + self.max_batch]))
        kps = np.concatenate(kps_all)
        owner_a = np.array(owner)
        for i in range(len(images)):
            res[i] = kps[owner_a == i]
        return res

    def _decode(self, sx: np.ndarray, sy: np.ndarray, metas) -> np.ndarray:
        x = sx.argmax(-1).astype(np.float32) / self.split
        y = sy.argmax(-1).astype(np.float32) / self.split
        score = np.minimum(sx.max(-1), sy.max(-1))
        out = np.zeros((len(metas), sx.shape[1], 3), np.float32)
        w, h = self.wh
        for j, (c, s) in enumerate(metas):
            out[j, :, 0] = x[j] / w * s[0] + c[0] - s[0] / 2
            out[j, :, 1] = y[j] / h * s[1] + c[1] - s[1] / 2
        out[..., 2] = score
        return out
