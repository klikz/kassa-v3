"""Yuz bo'yicha tanish: galereya va trek bo'yicha qaror (modelga bog'liq emas).

Har kadr alohida baholanadi, trek qarori kadrlar ovozidan chiqadi:

- Kadr bali: har shaxs uchun shu shaxsning eng yaqin `TOP_K` vektori o'xshashligining
  o'rtachasi. Kadr shaxsga **ovoz** beradi, agar bali shaxs chegarasidan yuqori va ikkinchi
  shaxsdan `vote_margin` farq qilsa (yon yuzda ikkalasi ham qattiqroq).
- Trek qarori: bir shaxsga kamida `votes_to_accept` ovoz va barcha ovozlarning `dominance`
  qismi. Yuzlar o'rtacha vektori solishtirilmaydi: o'rtacha shovqinni yo'qotib begona odam
  balini ham ko'taradi (s426: begonaning kadrlari 0.36-0.43, o'rtacha vektori 0.42 bo'lgan va
  chegaradan o'tib ketgan).
- Yangi mehmon: ovoz yo'q, galereyaga yaroqli `new_frames` ta kadr va ularda hech bir shaxs
  medianasi `unknown` dan past. Oraliqda (taniydi ham, begona ham emas) kutiladi: noto'g'ri
  ism qo'yishdan ismsiz qolgan yaxshi.
- Qaror doim tekshiriladi: ketma-ket `revoke_frames` ta qarshi kadr (boshqa shaxsga ovoz yoki
  sifatli old kadrda shu shaxsga bali `revoke_below` dan past; pastga qaragan xira kadr emas)
  qarorni bekor qiladi va trek yuzlari tozalanadi
  (trek boshqa odamga o'tib ketgan). Keyingi qaror faqat yangi kadrlardan.
- Trekning yuz holati boshqa trekka hech qachon o'tmaydi (eski "meros": chiqib ketayotgan
  odam o'rnida paydo bo'lgan yangi mijoz uning ismini va yuzlarini olib qolardi - s420).
- Galereyaga avtomatik vektor faqat barqaror tanilgan trekdan (`add_after` ta ovozdan keyin,
  qarshi kadrsiz), juda ishonchli va yangi rakursdagi kadrdan, shaxsga `add_every_s` da bir
  va trekdan `add_per_track` tadan ko'p emas.
- Bir odam bir vaqtda bir kamerada ikki trekda bo'lmaydi: shu kamerada boshqa trek hozir
  tanib turgan shaxs bu trekka ovoz olmaydi (`exclude`), lekin yangi mehmon ochishga to'sqinlik
  qiladi (o'sha odamning ikkinchi ramkasi bo'lishi mumkin).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from pydantic import BaseModel, Field

SETTINGS_KEY = "face"
TOP_K = 3


class FaceSettings(BaseModel):
    # Ballar SFace + AuraFace birgalikda (ikki kosinus o'rtachasi). O'lchov (2026-12-01,
    # yozuvlardan): o'z odami kadrlari 0.45-0.79, ikkinchi shaxsdan farqi 0.12-0.40; eng o'xshash
    # begona 0.36-0.43, farqi 0.02-0.08.
    vote: float = Field(default=0.46, ge=0.2, le=0.9)
    vote_margin: float = Field(default=0.10, ge=0, le=0.4)
    profile_extra: float = Field(default=0.04, ge=0, le=0.3)  # yon yuz: chegaraga qo'shiladi
    profile_margin: float = Field(default=0.14, ge=0, le=0.5)
    few_bonus: float = Field(default=0.03, ge=0, le=0.3)  # 3 tadan kam vektorli shaxs
    votes_to_accept: int = Field(default=3, ge=1, le=20)
    dominance: float = Field(default=0.8, ge=0.5, le=1)
    keep_slack: float = Field(default=0.06, ge=0, le=0.3)  # qarorni tasdiqlash: chegara - shu
    unknown: float = Field(default=0.40, ge=0.1, le=0.9)  # yangi mehmon: medianasi shundan past
    new_frames: int = Field(default=5, ge=2, le=30)
    revoke_below: float = Field(default=0.36, ge=0, le=0.9)
    revoke_frames: int = Field(default=3, ge=1, le=20)
    window: int = Field(default=20, ge=5, le=100)  # trekda saqlanadigan kadrlar
    window_s: float = Field(default=30, ge=5, le=600)
    fresh_s: float = Field(default=10, ge=1, le=600)  # shuncha vaqt ichida tasdiqlangan = yangi
    sface_shift: float = Field(default=0.06, ge=0, le=0.3)  # faqat SFace: chegaralar shuncha yuqori
    ensemble: bool = True  # AuraFace modeli bo'lsa ikkala model birga
    # kadr sifati: model vektori uzunligi (ensa, quloq, xira yuzda qisqa)
    min_norm: float = Field(default=15.0, ge=0, le=40)  # AuraFace; undan pasti solishtirilmaydi
    gallery_norm: float = Field(default=18.0, ge=0, le=40)  # yangi mehmon va galereya uchun
    sface_min_norm: float = Field(default=7.3, ge=0, le=20)  # AuraFace yo'q bo'lsa
    sface_gallery_norm: float = Field(default=8.9, ge=0, le=20)
    gallery_residual: float = Field(default=10.0, ge=1, le=100)  # yon yuz galereyaga kirmaydi
    min_quality: float = Field(default=0.30, ge=0, le=1)
    gallery_quality: float = Field(default=0.50, ge=0, le=1)
    gallery_min_px: float = Field(default=48, ge=16, le=300)
    profile: bool = True  # yon yuzlar tanishda ishlatiladi (yangi mehmon ochmaydi)
    auto_add: bool = True
    profile_add: bool = True  # galereyaga yon yuz ham (kassir ko'pincha yon tomoni bilan)
    add_after: int = Field(default=5, ge=1, le=100)
    add_score_extra: float = Field(default=0.06, ge=0, le=0.5)
    add_margin: float = Field(default=0.15, ge=0, le=0.5)
    add_max_similar: float = Field(default=0.85, ge=0.5, le=1)  # undan o'xshash = takror
    add_every_s: float = Field(default=20, ge=0, le=3600)
    add_per_track: int = Field(default=3, ge=0, le=50)
    max_auto_vectors: int = Field(default=40, ge=1, le=500)

    def for_mode(self, ensemble: bool) -> FaceSettings:
        """Faqat SFace ishlaganda ballar shkalasi boshqa: chegaralar `sface_shift` ga yuqori."""
        if ensemble:
            return self
        d = self.sface_shift
        return self.model_copy(update={
            "vote": self.vote + d, "unknown": self.unknown + d,
            "revoke_below": self.revoke_below + d,
        })  # fmt: skip


def normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float32).reshape(-1)
    return v / (np.linalg.norm(v) + 1e-9)


class Gallery:
    """Xotiradagi vektorlar jadvali (yuzlab vektor uchun NumPy yetarli)."""

    def __init__(self) -> None:
        self.vectors = np.zeros((0, 128), np.float32)  # o'lcham modelga qarab
        self.person_ids = np.zeros(0, np.int64)
        self.face_ids = np.zeros(0, np.int64)
        self.thresholds: dict[int, float] = {}  # shaxsga xos ovoz chegarasi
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
        v = normalize(vector)[None]
        self.vectors = np.vstack([self.vectors, v]) if len(self) else v
        self.person_ids = np.append(self.person_ids, person_id)
        self.face_ids = np.append(self.face_ids, face_id)

    def remove(self, face_ids: list[int]) -> None:
        keep = ~np.isin(self.face_ids, face_ids)
        self.vectors, self.person_ids = self.vectors[keep], self.person_ids[keep]
        self.face_ids = self.face_ids[keep]

    def count(self, person_id: int) -> int:
        return int((self.person_ids == person_id).sum())

    def person_scores(self, vec: np.ndarray) -> dict[int, float]:
        """Har shaxs: eng yaqin `TOP_K` vektor o'xshashligining o'rtachasi."""
        if not len(self):
            return {}
        sims = self.vectors @ normalize(vec)
        by: dict[int, list[float]] = {}
        for pid, s in zip(self.person_ids.tolist(), sims.tolist(), strict=True):
            by.setdefault(pid, []).append(s)
        return {pid: float(np.mean(sorted(v)[-TOP_K:])) for pid, v in by.items()}

    def similar_to_person(self, vec: np.ndarray, person_id: int) -> float:
        m = self.person_ids == person_id
        if not m.any():
            return 0.0
        return float((self.vectors[m] @ normalize(vec)).max())


def grade(
    cfg: FaceSettings, norm: float | None, sface_norm: float | None, residual: float = 0.0
) -> tuple[bool, bool]:
    """(solishtirsa bo'ladimi, galereyaga va yangi mehmonga yaroqlimi): vektor uzunligidan."""
    if norm is not None:
        value, low, high = norm, cfg.min_norm, cfg.gallery_norm
    elif sface_norm is not None:
        value, low, high = sface_norm, cfg.sface_min_norm, cfg.sface_gallery_norm
    else:
        return True, True
    usable = value >= low
    return usable, usable and value >= high and residual <= cfg.gallery_residual


@dataclass
class Sample:
    vector: np.ndarray
    quality: float
    pose: str
    ts: float
    payload: object = None  # namuna rasm va h.k.
    gallery_ok: bool = False  # galereyaga va yangi mehmonga yaroqli (old tomondan, katta, aniq)
    profile: bool = False  # yon yuz: faqat tanish uchun
    add_ok: bool = False  # yon yuz galereyaga yaroqli (o'lcham, norma)


@dataclass
class Frame:
    """Baholangan kadr."""

    sample: Sample
    scores: dict[int, float]  # barcha shaxslar bali (`exclude` dagilar ham)
    top: int | None  # ruxsat etilganlar ichida eng yaqini
    best: float
    second: float  # eng yaqinidan keyingi shaxs (har qanday)
    vote: int | None


@dataclass
class Decision:
    kind: str  # "match" | "new" | "add_sample" | "revoke"
    person_id: int | None
    similarity: float
    samples: list[Sample] = field(default_factory=list)


@dataclass
class TrackFaces:
    """Bitta trekning baholangan kadrlari va joriy qarori."""

    frames: list[Frame] = field(default_factory=list)
    person_id: int | None = None
    similarity: float = 0.0
    confirmed_ts: float = float("-inf")  # qaror oxirgi marta kadr bilan tasdiqlangan vaqt
    support: int = 0  # qarordan keyingi tasdiq ovozlari
    against: list[Frame] = field(default_factory=list)  # ketma-ket qarshi kadrlar
    added: int = 0  # shu trekdan galereyaga qo'shilganlar
    new_at: float = float("-inf")  # yangi mehmon so'ralgan vaqt

    def push(self, f: Frame, cfg: FaceSettings) -> None:
        now = f.sample.ts
        self.frames = [x for x in self.frames if now - x.sample.ts <= cfg.window_s]
        self.frames.append(f)
        del self.frames[: -cfg.window]


def _median(values: list[float]) -> float:
    return float(np.median(values)) if values else 0.0


class FaceIdentifier:
    """Treklar bo'yicha qaror: kimligi aniqlandi, yangi mehmon ochish kerak yoki kutish."""

    def __init__(self, gallery: Gallery, cfg: FaceSettings | None = None) -> None:
        self.gallery = gallery
        self.cfg = cfg or FaceSettings()
        self.tracks: dict[object, TrackFaces] = {}
        self.last_add: dict[int, float] = {}  # shaxs -> oxirgi avtomatik vektor vaqti

    def forget(self, key: object) -> None:
        self.tracks.pop(key, None)

    def state(self, key: object) -> TrackFaces | None:
        return self.tracks.get(key)

    def held(self, ts: float, keys: set | None = None) -> dict[int, object]:
        """Hozir tanib turilgan shaxslar: shaxs -> trek (`keys` berilsa faqat ular ichidan)."""
        out = {}
        for key, tf in self.tracks.items():
            if keys is not None and key not in keys:
                continue
            if tf.person_id is not None and ts - tf.confirmed_ts <= self.cfg.fresh_s:
                out[tf.person_id] = key
        return out

    # --- kadr bali --------------------------------------------------------------

    def need(self, person_id: int, profile: bool = False) -> float:
        """Shaxsga ovoz chegarasi."""
        cfg = self.cfg
        thr = self.gallery.thresholds.get(person_id, cfg.vote)
        if self.gallery.count(person_id) < TOP_K:
            thr += cfg.few_bonus
        return thr + (cfg.profile_extra if profile else 0.0)

    def score(self, s: Sample, exclude: frozenset[int] = frozenset()) -> Frame:
        cfg = self.cfg
        scores = self.gallery.person_scores(s.vector)
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        allowed = [kv for kv in ranked if kv[0] not in exclude]
        if not allowed:
            return Frame(s, scores, None, 0.0, ranked[0][1] if ranked else 0.0, None)
        top, best = allowed[0]
        second = max((v for p, v in ranked if p != top), default=0.0)
        margin = cfg.profile_margin if s.profile else cfg.vote_margin
        ok = best >= self.need(top, s.profile) and best - second >= margin
        return Frame(s, scores, top, best, second, top if ok else None)

    # --- qaror ------------------------------------------------------------------

    def observe(self, key: object, s: Sample,
                exclude: frozenset[int] = frozenset()) -> list[Decision]:  # fmt: skip
        """`exclude`: shu kamerada boshqa trekda hozir tanib turilgan shaxslar."""
        if s.quality < self.cfg.min_quality or (s.profile and not self.cfg.profile):
            return []
        tf = self.tracks.setdefault(key, TrackFaces())
        f = self.score(s, exclude)
        tf.push(f, self.cfg)
        if tf.person_id is not None:
            return self._check(tf, f)
        return self._decide(tf, s.ts)

    def _decide(self, tf: TrackFaces, ts: float) -> list[Decision]:
        cfg = self.cfg
        votes = Counter(f.vote for f in tf.frames if f.vote is not None)
        if votes:
            pid, n = votes.most_common(1)[0]
            if n >= cfg.votes_to_accept and n >= cfg.dominance * sum(votes.values()):
                sims = [f.best for f in tf.frames if f.vote == pid]
                tf.person_id, tf.similarity = pid, _median(sims)
                tf.confirmed_ts, tf.support, tf.against = ts, n, []
                return [Decision("match", pid, tf.similarity)]
            return []
        if ts - tf.new_at < cfg.window_s:
            return []  # yangi mehmon so'ralgan, ochilishi kutilmoqda
        good = [f for f in tf.frames if f.sample.gallery_ok]
        if len(good) < cfg.new_frames:
            return []
        for pid in set().union(*(f.scores for f in good)):
            vals = [f.scores.get(pid, 0.0) for f in good]
            if _median(vals) >= cfg.unknown or sum(v >= self.need(pid) for v in vals) >= 2:
                return []  # kimgadir o'xshab turibdi: kutiladi
        tf.new_at = ts
        best = sorted(good, key=lambda f: -f.sample.quality)[:3]
        top = max((f.best for f in good), default=0.0)
        return [Decision("new", None, top, [f.sample for f in best])]

    def _check(self, tf: TrackFaces, f: Frame) -> list[Decision]:
        """Qaror bor: kadr uni tasdiqlaydimi, unga qarshimi yoki betaraf."""
        cfg = self.cfg
        pid = tf.person_id
        assert pid is not None
        s = f.sample
        own = f.scores.get(pid, 0.0)
        if f.vote == pid or (f.top == pid and own >= self.need(pid, s.profile) - cfg.keep_slack):
            tf.against = []
            tf.confirmed_ts = s.ts
            tf.similarity = 0.7 * tf.similarity + 0.3 * own
            if f.vote == pid:
                tf.support += 1
                if self._can_add(tf, f):
                    tf.added += 1
                    self.last_add[pid] = s.ts
                    return [Decision("add_sample", pid, own, [s])]
            return []
        contrary = f.vote is not None and f.vote != pid
        # past ball faqat sifatli old kadrda dalil: xira, pastga qaragan kadr bekor qilmaydi
        weak = s.gallery_ok and not s.profile and own < cfg.revoke_below
        if contrary or weak:
            tf.against = [x for x in tf.against if s.ts - x.sample.ts <= cfg.window_s]
            tf.against.append(f)
            if len(tf.against) >= cfg.revoke_frames:
                fresh = tf.against
                tf.person_id, tf.similarity, tf.support, tf.added = None, 0.0, 0, 0
                tf.frames, tf.against = list(fresh), []  # keyingi qaror faqat yangi kadrlardan
                return [Decision("revoke", pid, own)]
        return []

    def _can_add(self, tf: TrackFaces, f: Frame) -> bool:
        cfg = self.cfg
        s, pid = f.sample, tf.person_id
        if not cfg.auto_add or pid is None or tf.support < cfg.add_after or tf.against:
            return False
        if s.profile:
            if not (cfg.profile_add and s.add_ok):
                return False
        elif not s.gallery_ok:
            return False
        if tf.added >= cfg.add_per_track or s.ts - self.last_add.get(pid, -1e18) < cfg.add_every_s:
            return False
        if f.best < self.need(pid, s.profile) + cfg.add_score_extra:
            return False
        if f.best - f.second < cfg.add_margin:
            return False
        return self.gallery.similar_to_person(s.vector, pid) < cfg.add_max_similar

    def assign(self, key: object, person_id: int, similarity: float, ts: float) -> None:
        """Yangi mehmon ochilgandan keyin trekka biriktirish."""
        tf = self.tracks.setdefault(key, TrackFaces())
        tf.person_id, tf.similarity, tf.confirmed_ts = person_id, similarity, ts
        tf.support, tf.against, tf.added = 0, [], 0
