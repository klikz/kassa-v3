"""Yuz: YuNet aniqlash, sifat bahosi, SFace vektori (OpenCV Zoo, Apache-2.0).

Yuz butun kadrda emas, trekdagi odamning bosh atrofidan kesilgan kichik rasmda qidiriladi
(tez va boshqa odamning yuzi aralashmaydi). YuNet orqadan ko'ringan boshni ham yuz deb olishi
mumkin, shuning uchun sifat bahosi tana nuqtalari (ko'z/burun ko'rinishi) va yuz nuqtalari
geometriyasini ham hisobga oladi.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.vision.models import MODELS_DIR

MODEL_NAME = "sface-2021dec"
DIM = 128

# YuNet qatori: x, y, w, h, o'ng_ko'z(x,y), chap_ko'z, burun, og'iz_o'ng, og'iz_chap, ishonch
_RE, _LE, _NOSE, _RM, _LM = (4, 5), (6, 7), (8, 9), (10, 11), (12, 13)


@dataclass
class FaceObs:
    vector: np.ndarray  # (128,) L2 normallangan
    quality: float  # 0..1
    pose: str  # old / chap / o'ng / yuqori / past
    yaw: float
    pitch: float
    size_px: float  # yuz kengligi tahlil kadri pikselida
    det_score: float
    blur: float
    aligned: np.ndarray  # 112x112 BGR (namuna rasm uchun)
    vector2: np.ndarray | None = None  # ikkinchi model (AuraFace) vektori
    norm: float | None = None  # AuraFace vektori uzunligi (sifat); model yo'q bo'lsa None
    sface_norm: float | None = None  # SFace vektori uzunligi
    residual: float = 0.0  # 5 yuz nuqtasining standart shaklga moslashish xatosi (112 kadrda, px)
    # yon yuz sifati: burchak va geometriya hisobga olinmagan (o'lcham, aniqlik, ishonch).
    # Kassir kameralarga yon tomoni bilan o'tiradi: uning yuzlarining aksariyati shunday
    profile_q: float = 0.0


# 112x112 tekislangan yuzdagi standart nuqtalar (ko'zlar, burun, og'iz burchaklari)
TEMPLATE = np.array(
    [[38.29, 51.70], [73.53, 51.50], [56.03, 71.74], [41.55, 92.37], [70.73, 92.20]], np.float32
)


def alignment_residual(row: np.ndarray) -> float:
    """Nuqtalarni burish, siljitish va masshtablash bilan standart shaklga eng yaxshi
    moslagandagi o'rtacha xato (px). Yon va egilgan yuzda katta."""
    pts = row[4:14].reshape(5, 2).astype(np.float64)
    a, b = pts - pts.mean(0), TEMPLATE - TEMPLATE.mean(0)
    var = float((a**2).sum(1).mean())
    if var < 1e-6:
        return 99.0
    u, s, vt = np.linalg.svd(b.T @ a / 5)
    d = np.diag([1.0, np.sign(np.linalg.det(u @ vt)) or 1.0])
    p = float(np.trace(np.diag(s) @ d)) / var * a @ (u @ d @ vt).T + TEMPLATE.mean(0)
    return float(np.sqrt(((p - TEMPLATE) ** 2).sum(1).mean()))


def face_geometry(row: np.ndarray) -> tuple[float, float, float, bool]:
    """(yaw, pitch nisbati, ko'zlar orasi, geometriya to'g'rimi)."""
    re, le = row[list(_RE)], row[list(_LE)]
    nose = row[list(_NOSE)]
    mouth = (row[list(_RM)] + row[list(_LM)]) / 2
    eye_mid = (re + le) / 2
    eye_d = float(np.linalg.norm(le - re))
    if eye_d < 1e-3:
        return 0.0, 0.0, 0.0, False
    yaw = float((nose[0] - eye_mid[0]) / eye_d)
    span = mouth[1] - eye_mid[1]
    pitch = float((nose[1] - eye_mid[1]) / span) if span > 1e-3 else 0.0
    w = float(row[2])
    ok = (
        le[0] > re[0]  # ko'zlar tartibi (oynadagi kabi emas)
        and eye_mid[1] < nose[1] < mouth[1] + 0.2 * eye_d
        and 0.2 < eye_d / max(w, 1e-3) < 0.75
    )
    return yaw, pitch, eye_d, ok


def pose_label(yaw: float, pitch: float) -> str:
    if yaw < -0.28:
        return "chap"
    if yaw > 0.28:
        return "o'ng"
    if pitch > 0.62:
        return "yuqori"  # yuqoridan ko'rinish (kamera balandda)
    if pitch < 0.38:
        return "past"
    return "old"


def quality_score(
    det_score: float, size_px: float, blur: float, yaw: float, geometry_ok: bool,
    kp_visible: float = 1.0, min_px: float = 36.0,
) -> float:  # fmt: skip
    if not geometry_ok or size_px < min_px:
        return 0.0
    size_f = min((size_px - min_px) / 50.0 + 0.4, 1.0)
    blur_f = float(np.clip(blur / 120.0, 0.0, 1.0))
    pose_f = float(np.clip(1.0 - max(abs(yaw) - 0.15, 0.0) / 0.6, 0.0, 1.0))
    det_f = float(np.clip((det_score - 0.6) / 0.3, 0.0, 1.0))
    return round(det_f * size_f * (0.3 + 0.7 * blur_f) * pose_f * kp_visible, 4)


MAX_YAW = 0.45
PITCH_RANGE = (0.2, 0.85)
# Yon yuz (burchak filtridan o'tmagan): sifati shu ko'paytuvchi bilan, galereyada "yon" guruhi.
# O'lchov (2026-12-01, kassir kamerasi va umumiy kamera, 2 daqiqa): kassir yuzlarining 99% i
# yon tomondan, ulardan AuraFace normasi >= 14 va sifati >= 0.45 bo'lganlarining 184/185 tasi
# galereyada to'g'ri odamga eng yaqin (median 0.48-0.63, ikkinchisidan farq 0.21-0.33).
PROFILE_Q = 0.9
PROFILE_POSE = "yon"


def frontal_enough(yaw: float, pitch: float) -> bool:
    """Tanish uchun yaroqli burchak: kuchli yon yoki juda egilgan yuz vektori ishonchsiz."""
    return abs(yaw) <= MAX_YAW and PITCH_RANGE[0] <= pitch <= PITCH_RANGE[1]


def face_matches_nose(row: np.ndarray, nose_xy: np.ndarray) -> bool:
    """Topilgan yuz shu odamnikimi: yuz burni tana nuqtasidagi burunga yaqin."""
    return float(np.linalg.norm(row[list(_NOSE)] - nose_xy)) <= 0.6 * float(row[2])


def keypoint_face_visibility(kps: np.ndarray | None) -> float:
    """Tana nuqtalari bo'yicha yuz kameraga qaraganmi: burun va ikkala ko'z ishonchi."""
    if kps is None or len(kps) < 5:
        return 1.0
    nose, le, re = kps[0, 2], kps[1, 2], kps[2, 2]
    v = min(nose, max(le, re))
    return float(np.clip((v - 0.3) / 0.4, 0.0, 1.0))


def head_region(box: np.ndarray, kps: np.ndarray | None, shape: tuple[int, ...]):
    """Bosh atrofidagi kvadrat (x1, y1, x2, y2) asl kadrda."""
    h, w = shape[:2]
    x1, y1, x2, y2 = box[:4]
    bw = x2 - x1
    if kps is not None and len(kps) >= 7:
        face = kps[:5][kps[:5, 2] > 0.3]
        sh = kps[5:7][kps[5:7, 2] > 0.3]
        if len(face) >= 2:
            cx, cy = face[:, 0].mean(), face[:, 1].mean()
            side = (abs(sh[0, 0] - sh[1, 0]) * 1.6) if len(sh) == 2 else bw * 0.8
            side = float(np.clip(side, bw * 0.35, bw * 1.2))
            return _clip_square(cx, cy, side, w, h)
    side = bw * 0.9
    return _clip_square((x1 + x2) / 2, y1 + side * 0.45, side, w, h)


def _clip_square(cx, cy, side, w, h):
    return (
        int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0)),
        int(min(cx + side / 2, w)), int(min(cy + side / 2, h)),
    )  # fmt: skip


class FaceEngine:
    """YuNet + SFace (OpenCV, CPU). Bir nechta oqimdan chaqirilsa ham xavfsiz (qulf bilan)."""

    def __init__(
        self,
        det_path: Path = MODELS_DIR / "face_yunet_2023mar.onnx",
        rec_path: Path = MODELS_DIR / "face_sface_2021dec.onnx",
        crop_size: int = 320,
        det_thr: float = 0.6,
    ):
        for p in (det_path, rec_path):
            if not p.is_file():
                raise FileNotFoundError(f"Model topilmadi: {p} (tools.prepare_models)")
        size = (crop_size, crop_size)
        self.det = cv2.FaceDetectorYN.create(str(det_path), "", size, det_thr, 0.3, 20)
        self.rec = cv2.FaceRecognizerSF.create(str(rec_path), "")
        self.crop_size = crop_size
        self.lock = threading.Lock()
        self.second = None  # ikkinchi vektor modeli (`vision` o'rnatadi: face2.AuraFace)

    def _detect(self, img: np.ndarray) -> np.ndarray:
        self.det.setInputSize((img.shape[1], img.shape[0]))
        _, faces = self.det.detect(img)
        return np.zeros((0, 15), np.float32) if faces is None else faces

    def _observe(self, img: np.ndarray, row: np.ndarray, scale: float, kp_vis: float) -> FaceObs:
        aligned = self.rec.alignCrop(img, row)
        vec = self.rec.feature(aligned).reshape(-1).astype(np.float32)
        sface_norm = float(np.linalg.norm(vec))
        vec /= sface_norm + 1e-9
        gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        yaw, pitch, _, ok = face_geometry(row)
        size_px = float(row[2]) / scale
        q = quality_score(float(row[14]), size_px, blur, yaw, ok, kp_vis)
        pq = round(quality_score(float(row[14]), size_px, blur, 0.0, True, kp_vis) * PROFILE_Q, 4)
        vec2, norm = None, None
        if self.second is not None:
            vec2, norm = self.second.embed(aligned)
        frontal = q > 0 and frontal_enough(yaw, pitch)
        return FaceObs(vec, q, pose_label(yaw, pitch) if frontal else PROFILE_POSE, yaw, pitch,
                       size_px, float(row[14]), blur, aligned, vec2, norm, sface_norm,
                       alignment_residual(row), pq)  # fmt: skip

    def from_track(
        self, frame: np.ndarray, box: np.ndarray, kps: np.ndarray | None = None
    ) -> FaceObs | None:
        """Trekdagi odamning yuzi (bo'lmasa None)."""
        x1, y1, x2, y2 = head_region(box, kps, frame.shape)
        if x2 - x1 < 16 or y2 - y1 < 16:
            return None
        crop = frame[y1:y2, x1:x2]
        k = self.crop_size / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR)
        with self.lock:
            faces = self._detect(crop)
            # qo'shni odamning yuzi kesmaga tushib qolsa olinmaydi
            if len(faces) and kps is not None and len(kps) and kps[0, 2] >= 0.5:
                nose = (kps[0, :2] - (x1, y1)) * k
                faces = faces[[face_matches_nose(f, nose) for f in faces]]
            if not len(faces):
                return None
            # bosh markaziga eng yaqin va ishonchli yuz
            c = np.array([crop.shape[1] / 2, crop.shape[0] / 2])
            centers = faces[:, :2] + faces[:, 2:4] / 2
            dist = np.linalg.norm(centers - c, axis=1) / crop.shape[1]
            row = faces[np.argmax(faces[:, 14] - dist)]
            return self._observe(crop, row, k, keypoint_face_visibility(kps))

    def from_image(self, img: np.ndarray, max_side: int = 1280) -> FaceObs | None:
        """Yuklangan rasm yoki kamera kadri: eng katta yuz.

        Kichik yuzda YuNet nuqtalari noaniq, shuning uchun topilgan yuz atrofi kesilib,
        `crop_size` ga kattalashtiriladi va qayta aniqlanadi (trekdagi kabi).
        """
        k = min(1.0, max_side / max(img.shape[:2]))
        im = cv2.resize(img, None, fx=k, fy=k) if k < 1 else img
        with self.lock:
            faces = self._detect(im)
            if not len(faces):
                return None
            x, y, w, h = faces[np.argmax(faces[:, 2] * faces[:, 3]), :4] / k
        side = max(w, h) * 2.2
        x1, y1, x2, y2 = _clip_square(x + w / 2, y + h / 2, side, img.shape[1], img.shape[0])
        crop = img[y1:y2, x1:x2]
        kc = self.crop_size / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=kc, fy=kc, interpolation=cv2.INTER_LINEAR)
        with self.lock:
            faces = self._detect(crop)
            if not len(faces):
                return None
            c = np.array([crop.shape[1] / 2, crop.shape[0] / 2])
            dist = np.linalg.norm(faces[:, :2] + faces[:, 2:4] / 2 - c, axis=1) / crop.shape[1]
            row = faces[np.argmax(faces[:, 14] - dist)]
            return self._observe(crop, row, kc, 1.0)


_engine: FaceEngine | None = None
_engine_lock = threading.Lock()


def get_engine() -> FaceEngine:
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = FaceEngine()
        return _engine
