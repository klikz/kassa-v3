"""Yuz bo'yicha tanish: galereya, chegara va trek bo'yicha qaror (modelga bog'liq emas).

- Har shaxsga bir nechta vektor; o'xshashlik = shaxs vektorlari ichidagi eng yuqori kosinus.
- Chegara umumiy (`FaceSettings.threshold`) yoki shaxsga xos (`persons.face_threshold`).
- Eng yaqin ikkinchi shaxsdan `margin` farq bo'lmasa qaror qilinmaydi (o'xshash odamlar).
- Bitta kadr bo'yicha qaror qilinmaydi: trekda bir nechta sifatli yuz to'planadi, ularning
  o'rtacha vektori solishtiriladi. Aniq notanish bo'lsa (`threshold - unknown_gap` dan past)
  yangi "Mehmon #N" ochiladi; oraliq zonada kutiladi.
- Galereyaga avtomatik yangi vektor faqat ishonchli tanishda, sifatli va yangi rakursdagi yuzdan.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from pydantic import BaseModel, Field

SETTINGS_KEY = "face"


class FaceSettings(BaseModel):
    threshold: float = Field(default=0.40, ge=0.2, le=0.9)  # SFace kosinus (OpenCV: 0.363)
    margin: float = Field(default=0.05, ge=0, le=0.3)
    unknown_gap: float = Field(default=0.08, ge=0, le=0.3)  # yangi shaxs: threshold - gap dan past
    min_quality: float = Field(default=0.30, ge=0, le=1)  # solishtirishga olinadigan yuz
    new_person_quality: float = Field(default=0.50, ge=0, le=1)  # yangi shaxs ochish uchun
    samples_to_decide: int = Field(default=3, ge=1, le=20)
    auto_add_quality: float = Field(default=0.65, ge=0, le=1)
    auto_add_margin: float = Field(default=0.10, ge=0, le=0.5)  # threshold + shu dan yuqori bo'lsa
    auto_add_max_similar: float = Field(default=0.85, ge=0.5, le=1)  # undan o'xshash = takror
    max_auto_vectors: int = Field(default=40, ge=1, le=500)


@dataclass
class Match:
    person_id: int | None
    similarity: float
    second_similarity: float
    threshold: float
    accepted: bool


class Gallery:
    """Xotiradagi vektorlar jadvali (yuzlab vektor uchun NumPy yetarli)."""

    def __init__(self) -> None:
        self.vectors = np.zeros((0, 128), np.float32)
        self.person_ids = np.zeros(0, np.int64)
        self.face_ids = np.zeros(0, np.int64)
        self.thresholds: dict[int, float] = {}
        self.names: dict[int, str] = {}
        self.roles: dict[int, str] = {}

    def __len__(self) -> int:
        return len(self.person_ids)

    def set(self, rows: list[tuple[int, int, np.ndarray]], persons: dict[int, tuple]) -> None:
        """rows: (face_id, person_id, vector); persons: id -> (name, role, threshold|None)."""
        rows = [r for r in rows if r[1] in persons]
        self.face_ids = np.array([r[0] for r in rows], np.int64)
        self.person_ids = np.array([r[1] for r in rows], np.int64)
        self.vectors = (
            np.stack([normalize(r[2]) for r in rows]).astype(np.float32)
            if rows else np.zeros((0, 128), np.float32)
        )  # fmt: skip
        self.names = {pid: p[0] for pid, p in persons.items()}
        self.roles = {pid: p[1] for pid, p in persons.items()}
        self.thresholds = {pid: p[2] for pid, p in persons.items() if p[2] is not None}

    def add(self, face_id: int, person_id: int, vector: np.ndarray) -> None:
        self.vectors = np.vstack([self.vectors, normalize(vector)[None]])
        self.person_ids = np.append(self.person_ids, person_id)
        self.face_ids = np.append(self.face_ids, face_id)

    def person_scores(self, vec: np.ndarray) -> dict[int, float]:
        if not len(self):
            return {}
        sims = self.vectors @ normalize(vec)
        out: dict[int, float] = {}
        for pid, s in zip(self.person_ids.tolist(), sims.tolist(), strict=True):
            if s > out.get(pid, -1.0):
                out[pid] = s
        return out

    def match(self, vec: np.ndarray, cfg: FaceSettings) -> Match:
        scores = self.person_scores(vec)
        if not scores:
            return Match(None, 0.0, 0.0, cfg.threshold, False)
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        pid, best = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        thr = self.thresholds.get(pid, cfg.threshold)
        accepted = best >= thr and best - second >= cfg.margin
        return Match(pid, float(best), float(second), thr, accepted)

    def similar_to_person(self, vec: np.ndarray, person_id: int) -> float:
        m = self.person_ids == person_id
        if not m.any():
            return 0.0
        return float((self.vectors[m] @ normalize(vec)).max())


def normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float32).reshape(-1)
    return v / (np.linalg.norm(v) + 1e-9)


@dataclass
class Sample:
    vector: np.ndarray
    quality: float
    pose: str
    ts: float
    payload: object = None  # namuna rasm va h.k.


@dataclass
class Decision:
    kind: str  # "match" | "new" | "add_sample"
    person_id: int | None
    similarity: float
    samples: list[Sample] = field(default_factory=list)


@dataclass
class TrackFaces:
    """Bitta trek uchun yig'ilgan yuzlar va joriy qaror."""

    samples: list[Sample] = field(default_factory=list)
    person_id: int | None = None
    similarity: float = 0.0
    decided_at_n: int = 0
    keep: int = 8

    def add(self, s: Sample) -> None:
        self.samples.append(s)
        self.samples.sort(key=lambda x: -x.quality)
        del self.samples[self.keep :]

    def mean_vector(self, min_q: float) -> np.ndarray | None:
        good = [s for s in self.samples if s.quality >= min_q]
        if not good:
            return None
        w = np.array([s.quality for s in good], np.float32)
        return normalize((np.stack([s.vector for s in good]) * w[:, None]).sum(0))


class FaceIdentifier:
    """Treklar bo'yicha qaror: kimligi aniqlandi, yangi shaxs ochish kerak yoki kutish."""

    def __init__(self, gallery: Gallery, cfg: FaceSettings | None = None) -> None:
        self.gallery = gallery
        self.cfg = cfg or FaceSettings()
        self.tracks: dict[object, TrackFaces] = {}

    def forget(self, key: object) -> None:
        self.tracks.pop(key, None)

    def state(self, key: object) -> TrackFaces | None:
        return self.tracks.get(key)

    def observe(self, key: object, s: Sample) -> list[Decision]:
        cfg = self.cfg
        if s.quality < cfg.min_quality:
            return []
        tf = self.tracks.setdefault(key, TrackFaces())
        tf.add(s)
        good = [x for x in tf.samples if x.quality >= cfg.min_quality]
        if len(good) < cfg.samples_to_decide:
            return []
        out: list[Decision] = []
        mean = tf.mean_vector(cfg.min_quality)
        assert mean is not None
        m = self.gallery.match(mean, cfg)
        if m.accepted and m.person_id is not None:
            if tf.person_id != m.person_id:
                tf.person_id = m.person_id
                out.append(Decision("match", m.person_id, m.similarity))
            tf.similarity = m.similarity
            # galereyani yangi rakurs bilan boyitish (faqat ishonchli tanishda)
            if (
                s.quality >= cfg.auto_add_quality
                and m.similarity >= m.threshold + cfg.auto_add_margin
                and float(self.gallery.person_scores(s.vector).get(m.person_id, 0.0)) >= m.threshold
                and self.gallery.similar_to_person(s.vector, m.person_id) < cfg.auto_add_max_similar
            ):
                out.append(Decision("add_sample", m.person_id, m.similarity, [s]))
        elif tf.person_id is None:
            strong = [x for x in good if x.quality >= cfg.new_person_quality]
            clearly_unknown = m.person_id is None or m.similarity < m.threshold - cfg.unknown_gap
            if clearly_unknown and len(strong) >= cfg.samples_to_decide:
                out.append(Decision("new", None, m.similarity, strong[:3]))
        return out

    def assign(self, key: object, person_id: int, similarity: float = 1.0) -> None:
        """Yangi shaxs ochilgandan keyin trekka biriktirish."""
        tf = self.tracks.setdefault(key, TrackFaces())
        tf.person_id = person_id
        tf.similarity = similarity
