"""ByteTrack: bitta kamera ichida odamlarni kuzatish (Zhang va boshq., 2022; o'z amalga oshirish).

Ikki bosqichli bog'lash: avval ishonchli detektsiyalar, keyin qolgan treklar past ishonchlilar
bilan (to'silib qolgan odamning xira detektsiyasi treki uzilmasin). Harakat Kalman filtri bilan
(markaz, nisbat, balandlik + tezliklar). Yo'qolgan trek `lost_s` soniya saqlanadi va qaytsa o'sha
raqam bilan davom etadi. Vaqt kadr raqami emas, soniyada: kamera kadr tezligi o'zgarsa ham ishlaydi.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
from loguru import logger
from scipy.optimize import linear_sum_assignment


class State(Enum):
    new = 0
    tracked = 1
    lost = 2
    removed = 3


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), np.float32)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area_a = np.prod(a[:, 2:4] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:4] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def _xyah(box: np.ndarray) -> np.ndarray:
    w, h = box[2] - box[0], box[3] - box[1]
    return np.array([box[0] + w / 2, box[1] + h / 2, w / max(h, 1e-6), h], np.float64)


def _xyxy(m: np.ndarray) -> np.ndarray:
    w = m[2] * m[3]
    return np.array([m[0] - w / 2, m[1] - m[3] / 2, m[0] + w / 2, m[1] + m[3] / 2], np.float32)


class Kalman:
    """Doimiy tezlik modeli, holat [x, y, a, h, vx, vy, va, vh]; shovqin balandlikka nisbatan."""

    POS = 1 / 20
    VEL = 1 / 160

    def __init__(self, box: np.ndarray):
        z = _xyah(box)
        self.x = np.r_[z, np.zeros(4)]
        h = z[3]
        std = [2 * self.POS * h, 2 * self.POS * h, 1e-2, 2 * self.POS * h,
               10 * self.VEL * h, 10 * self.VEL * h, 1e-5, 10 * self.VEL * h]  # fmt: skip
        self.P = np.diag(np.square(std))

    def predict(self, dt: float) -> None:
        # Tezlik "25 kadr/s dagi bir kadr" birligida (ByteTrack shovqin sozlamalari shunga mos)
        k = max(dt, 1e-3) * 25
        f = np.eye(8)
        f[:4, 4:] = np.eye(4) * k
        h = self.x[3]
        std = [self.POS * h, self.POS * h, 1e-2, self.POS * h,
               self.VEL * h, self.VEL * h, 1e-5, self.VEL * h]  # fmt: skip
        q = np.diag(np.square(std)) * k
        self.x = f @ self.x
        self.P = f @ self.P @ f.T + q

    def update(self, box: np.ndarray) -> None:
        z = _xyah(box)
        h = self.x[3]
        r = np.diag(np.square([self.POS * h, self.POS * h, 1e-1, self.POS * h]))
        hm = np.eye(4, 8)
        s = hm @ self.P @ hm.T + r
        k = self.P @ hm.T @ np.linalg.inv(s)
        self.x = self.x + k @ (z - hm @ self.x)
        self.P = (np.eye(8) - k @ hm) @ self.P

    @property
    def box(self) -> np.ndarray:
        return _xyxy(self.x)


@dataclass
class Track:
    id: int
    kf: Kalman
    score: float
    first_ts: float
    last_ts: float
    state: State = State.new
    hits: int = 1
    det_index: int = -1  # shu kadrdagi detektsiya raqami (-1 = ko'rinmadi, faqat bashorat)
    data: dict = field(default_factory=dict)  # tashqi ma'lumot (nuqtalar va h.k.)

    @property
    def box(self) -> np.ndarray:
        return self.kf.box


@dataclass
class TrackerConfig:
    high_thr: float = 0.5  # birinchi bosqich va yangi trek ochish
    low_thr: float = 0.15  # ikkinchi bosqich
    new_thr: float = 0.6  # yangi trek uchun minimal ishonch
    match_iou: float = 0.2  # birinchi bosqich: 1 - IoU <= 0.8
    low_match_iou: float = 0.5
    new_match_iou: float = 0.3  # tasdiqlanmagan trek
    lost_s: float = 2.0  # yo'qolgan trek shuncha soniya saqlanadi
    min_hits: int = 2  # tasdiqlash uchun ketma-ket topilish


class ByteTracker:
    def __init__(self, cfg: TrackerConfig | None = None):
        self.cfg = cfg or TrackerConfig()
        self.tracks: list[Track] = []
        self.next_id = 1
        self.last_ts: float | None = None
        self.embs: np.ndarray | None = None
        self.started: list[Track] = []  # oxirgi update'da tasdiqlanganlar
        self.ended: list[Track] = []  # oxirgi update'da o'chirilganlar

    def _match(self, tracks: list[Track], dets: np.ndarray, min_iou: float,
               embs: np.ndarray | None = None):  # fmt: skip
        if not tracks or not len(dets):
            return [], list(range(len(tracks))), list(range(len(dets)))
        iou = iou_matrix(np.stack([t.box for t in tracks]), dets[:, :4])
        cost = self._cost(tracks, dets, iou, min_iou, embs)
        rows, cols = linear_sum_assignment(cost)
        pairs = [(r, c) for r, c in zip(rows, cols, strict=True) if cost[r, c] < 1e4]
        mr = {r for r, _ in pairs}
        mc = {c for _, c in pairs}
        return (
            pairs,
            [i for i in range(len(tracks)) if i not in mr],
            [j for j in range(len(dets)) if j not in mc],
        )

    def _cost(self, tracks, dets, iou, min_iou, embs) -> np.ndarray:
        cost = 1 - iou * dets[None, :, 4]  # ByteTrack "fuse score"
        cost[iou < min_iou] = 1e5
        return cost

    def update(self, dets: np.ndarray, ts: float, embs: np.ndarray | None = None,
               frame: np.ndarray | None = None) -> list[Track]:  # fmt: skip
        """dets: (N, 5) xyxy + ishonch. Qaytaradi: hozir kuzatilayotgan tasdiqlangan treklar.
        `embs` (N, D): re-ID vektorlari (`BotSortTracker`), `frame`: kadr (`McByteAdapter`)."""
        cfg = self.cfg
        self.embs = embs
        dt = 0.04 if self.last_ts is None else max(ts - self.last_ts, 1e-3)
        self.last_ts = ts
        self.started, self.ended = [], []
        dets = np.asarray(dets, np.float32).reshape(-1, 5)
        idx_all = np.arange(len(dets))
        hi = dets[:, 4] >= cfg.high_thr
        lo = ~hi & (dets[:, 4] >= cfg.low_thr)

        for t in self.tracks:
            t.kf.predict(dt)
            t.det_index = -1

        active = [t for t in self.tracks if t.state in (State.tracked, State.lost)]
        new = [t for t in self.tracks if t.state is State.new]

        # 1) ishonchli detektsiyalar <-> faol va yo'qolgan treklar
        hi_idx = idx_all[hi]
        pairs, um_t, um_d = self._match(active, dets[hi_idx], cfg.match_iou,
                                        None if embs is None else embs[hi_idx])  # fmt: skip
        for r, c in pairs:
            self._apply(active[r], dets[hi_idx[c]], int(hi_idx[c]), ts)
        rest_hi = hi_idx[um_d]

        # 2) qolgan kuzatilayotgan treklar <-> past ishonchlilar
        remain = [active[i] for i in um_t if active[i].state is State.tracked]
        lo_idx = idx_all[lo]
        pairs, um_t2, _ = self._match(remain, dets[lo_idx], cfg.low_match_iou)
        for r, c in pairs:
            self._apply(remain[r], dets[lo_idx[c]], int(lo_idx[c]), ts)
        for i in um_t2:
            remain[i].state = State.lost
        for i in um_t:
            t = active[i]
            if t.state is State.lost and ts - t.last_ts > cfg.lost_s:
                t.state = State.removed

        # 3) tasdiqlanmagan treklar <-> qolgan ishonchlilar
        pairs, um_new, um_d3 = self._match(new, dets[rest_hi], cfg.new_match_iou)
        for r, c in pairs:
            self._apply(new[r], dets[rest_hi[c]], int(rest_hi[c]), ts)
        for i in um_new:
            new[i].state = State.removed

        # 4) yangi treklar
        for c in um_d3:
            j = int(rest_hi[c])
            if dets[j, 4] < cfg.new_thr:
                continue
            t = Track(self.next_id, Kalman(dets[j, :4]), float(dets[j, 4]), ts, ts, det_index=j)
            self._seen(t, j)
            self.next_id += 1
            if cfg.min_hits <= 1:
                t.state = State.tracked
                self.started.append(t)
            self.tracks.append(t)

        self.ended = [t for t in self.tracks if t.state is State.removed and t.hits >= cfg.min_hits]
        self.tracks = [t for t in self.tracks if t.state is not State.removed]
        return [t for t in self.tracks if t.state is State.tracked]

    def _apply(self, t: Track, det: np.ndarray, j: int, ts: float) -> None:
        t.kf.update(det[:4])
        t.score = float(det[4])
        t.last_ts = ts
        t.hits += 1
        t.det_index = j
        if t.state is State.new and t.hits >= self.cfg.min_hits:
            self.started.append(t)
        t.state = State.tracked
        self._seen(t, j)

    def _seen(self, t: Track, j: int) -> None:
        """Trek shu kadrda `j` detektsiya bilan topildi."""

    def flush(self) -> list[Track]:
        """Jarayon to'xtaganda: tasdiqlangan barcha treklarni tugatilgan deb qaytaradi."""
        out = [t for t in self.tracks if t.state is not State.new]
        self.tracks = []
        return out


class BotSortTracker(ByteTracker):
    """BoT-SORT + ReID (Aharon va boshq., 2022; o'z amalga oshirish). Kamera qo'zg'almas, shuning
    uchun kamera harakati tuzatilmaydi. Ishonchli detektsiyalarda harakat (IoU) va ko'rinish
    (re-ID) xarajatining kichigi olinadi; ko'rinish faqat joyi ham yaqin bo'lsa hisobga olinadi."""

    APPEARANCE = 0.25  # (1 - cos) / 2 shundan kichik bo'lsa ko'rinish o'xshash
    PROXIMITY = 0.5  # 1 - IoU shundan katta bo'lsa ko'rinish hisobga olinmaydi
    EMA = 0.9

    def _cost(self, tracks, dets, iou, min_iou, embs):
        cost = super()._cost(tracks, dets, iou, min_iou, embs)
        if embs is None:
            return cost
        for r, t in enumerate(tracks):
            f = t.data.get("_reid")
            if f is None:
                continue
            d = (1.0 - embs @ f) / 2.0
            d[(d > self.APPEARANCE) | (1.0 - iou[r] > self.PROXIMITY)] = 1.0
            near = d < 1.0
            cost[r, near] = np.minimum(cost[r, near], d[near])
            # joyi mos, lekin ko'rinishi aniq boshqa odam: yonma-yon o'tishda almashib ketmasin
            other = (1.0 - embs @ f) / 2.0 > 2 * self.APPEARANCE
            cost[r, other] = 1e5
        return cost

    def _seen(self, t: Track, j: int) -> None:
        if self.embs is None or j >= len(self.embs) or not np.any(self.embs[j]):
            return
        old = t.data.get("_reid")
        f = self.embs[j] if old is None else self.EMA * old + (1 - self.EMA) * self.embs[j]
        t.data["_reid"] = f / (np.linalg.norm(f) + 1e-9)


class McByteAdapter:
    """McByte (`roboflow/trackers`, Apache-2.0; SAM va Cutie niqoblari bilan). Ixtiyoriy
    bog'liqlik: `uv pip install "trackers[mask]"`. Og'ir: real vaqtga sig'masligi mumkin, shuning
    uchun avval yozuv ustida solishtiriladi (`tools.compare_models`)."""

    def __init__(self, cfg: TrackerConfig | None = None, tracker: Any | None = None,
                 fps: float = 25.0):  # fmt: skip
        self.cfg = cfg or TrackerConfig()
        if tracker is None:  # pragma: no cover - GPU va qo'shimcha paket talab qiladi
            from trackers import McByteTracker

            tracker = McByteTracker(
                lost_track_buffer=int(self.cfg.lost_s * 30), frame_rate=fps, enable_cmc=False,
                track_activation_threshold=self.cfg.new_thr,
                high_conf_det_threshold=self.cfg.high_thr, enable_mask_manager=True,
            )  # fmt: skip
        self.impl = tracker
        self.tracks: dict[int, Track] = {}
        self.started: list[Track] = []
        self.ended: list[Track] = []

    def _detections(self, dets: np.ndarray):
        import supervision as sv

        return sv.Detections(xyxy=dets[:, :4], confidence=dets[:, 4],
                             class_id=np.zeros(len(dets), int),
                             data={"index": np.arange(len(dets))})  # fmt: skip

    def update(self, dets: np.ndarray, ts: float, embs: np.ndarray | None = None,
               frame: np.ndarray | None = None) -> list[Track]:  # fmt: skip
        self.started, self.ended = [], []
        dets = np.asarray(dets, np.float32).reshape(-1, 5)
        rgb = None if frame is None else np.ascontiguousarray(frame[..., ::-1])
        got = self.impl.update(self._detections(dets), frame=rgb, timestamp=ts)
        for t in self.tracks.values():
            t.det_index = -1
        for box, score, tid, j in zip(got.xyxy, got.confidence, got.tracker_id,
                                      got.data["index"], strict=True):  # fmt: skip
            if int(tid) < 0:
                continue
            t = self.tracks.get(int(tid) + 1)
            if t is None:
                t = Track(int(tid) + 1, Kalman(box), float(score), ts, ts)
                self.tracks[t.id] = t
                self.started.append(t)
            t.kf = Kalman(np.asarray(box, float))
            t.score, t.last_ts, t.state, t.det_index = float(score), ts, State.tracked, int(j)
            t.hits += 1
        for tid in [i for i, t in self.tracks.items() if ts - t.last_ts > self.cfg.lost_s]:
            self.ended.append(self.tracks.pop(tid))
        return [t for t in self.tracks.values() if t.det_index >= 0]

    def flush(self) -> list[Track]:
        out, self.tracks = list(self.tracks.values()), {}
        return out


TRACKERS = ("bytetrack", "botsort", "mcbyte")


def make_tracker(kind: str = "bytetrack"):
    """Tanlangan kuzatuvchi; ishga tushmasa ByteTrack."""
    if kind == "botsort":
        return BotSortTracker()
    if kind == "mcbyte":
        try:
            return McByteAdapter()
        except Exception as e:  # noqa: BLE001 - paket yo'q yoki GPU yetmadi
            logger.warning("McByte ishga tushmadi ({}), ByteTrack ishlatiladi", e)
    return ByteTracker()
