"""Kiyim bo'yicha tanish: namuna, profil, solishtirish va qaror (modelga bog'liq emas).

- Har namunada ikkita re-ID vektori: butun tana va ustki qism (yelkadan songacha), hamda ustki
  va pastki kiyim rang histogrammasi.
- Kassa kameralari (mijoz, kassir) odamni stol ortidan ko'radi: ular ishtirok etgan
  solishtirishda faqat ustki qism (vektor va rang) ishlatiladi.
- Profil = bir nechta namuna (har xil rakurs). Profilga yangi namuna faqat ishonchli bog'lanishda
  qo'shiladi (bir trek ichida, to'silmagan, sifatli); takror namuna olinmaydi.
- Qaror: eng yaxshi nomzod chegaradan yuqori va ikkinchisidan `margin` farq qilsa.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from pydantic import BaseModel, Field

SETTINGS_KEY = "appearance"
CASH_ROLES = frozenset({"customer", "cashier"})


class AppearanceSettings(BaseModel):
    threshold: float = Field(default=0.62, ge=0.3, le=0.95)  # umumiy ball (0..1)
    margin: float = Field(default=0.06, ge=0, le=0.3)
    reid_weight: float = Field(default=0.7, ge=0, le=1)  # qolgani rang
    color_veto: float = Field(default=0.35, ge=0, le=1)  # rang shundan past = boshqa kiyim
    min_quality: float = Field(default=0.30, ge=0, le=1)
    add_quality: float = Field(default=0.45, ge=0, le=1)
    add_max_similar: float = Field(default=0.93, ge=0.5, le=1)  # undan o'xshash = takror
    max_samples: int = Field(default=12, ge=1, le=100)
    samples_to_decide: int = Field(default=2, ge=1, le=20)
    memory_s: float = Field(default=600, ge=10, le=7200)  # tugagan trek profili saqlanadi


@dataclass
class AppearanceObs:
    vec_full: np.ndarray | None  # L2 normallangan
    vec_upper: np.ndarray | None
    upper_color: np.ndarray | None  # L1 normallangan histogramma
    lower_color: np.ndarray | None
    full_body: bool
    view: str  # old / orqa / yon / ""
    quality: float
    camera_id: str = ""
    ts: float = 0.0
    upper_hex: str = ""
    lower_hex: str = ""
    image: np.ndarray | None = None  # namuna rasm (kichik)


@dataclass
class Score:
    total: float
    reid: float
    color: float
    upper_only: bool


def upper_only_for(role_a: str, role_b: str) -> bool:
    return role_a in CASH_ROLES or role_b in CASH_ROLES


def _cos(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None:
        return None
    return float(np.dot(a, b))


def color_similarity(p: np.ndarray | None, q: np.ndarray | None) -> float | None:
    """Bhattacharyya koeffitsienti (1 = bir xil taqsimot)."""
    if p is None or q is None:
        return None
    return float(np.sqrt(np.clip(p, 0, None) * np.clip(q, 0, None)).sum())


def reid_to_unit(cos: float) -> float:
    """Markazlangan re-ID kosinusini 0..1 shkalaga: 0.15 dan past = 0, 0.65 dan yuqori = 1."""
    return float(np.clip((cos - 0.15) / 0.5, 0.0, 1.0))


def compare(
    a: AppearanceObs, b: AppearanceObs, upper_only: bool, reid_weight: float = 0.7,
    color_veto: float = 0.35,
) -> Score | None:  # fmt: skip
    if upper_only:
        reid = _cos(a.vec_upper, b.vec_upper)
        color = color_similarity(a.upper_color, b.upper_color)
    else:
        reid = _cos(a.vec_full, b.vec_full) if a.full_body and b.full_body else None
        if reid is None:
            reid = _cos(a.vec_upper, b.vec_upper)
        cu = color_similarity(a.upper_color, b.upper_color)
        cl = color_similarity(a.lower_color, b.lower_color) if a.full_body and b.full_body else None
        parts = [c for c in (cu, cl) if c is not None]
        # ustki kiyim ko'proq ko'rinadi va ishonchliroq
        color = (
            (0.6 * cu + 0.4 * cl)
            if cu is not None and cl is not None
            else (parts[0] if parts else None)
        )
    if reid is None and color is None:
        return None
    if reid is None:
        total = color  # type: ignore[assignment]
    elif color is None:
        total = reid_to_unit(reid)
    else:
        total = reid_weight * reid_to_unit(reid) + (1 - reid_weight) * color
    if color is not None and color < color_veto:
        # rang aniq boshqa: re-ID yuqori bo'lsa ham rad etiladi (fon o'xshashligi va h.k.)
        total *= color / color_veto
    return Score(float(total), float(reid or 0.0), float(color or 0.0), upper_only)


@dataclass
class Profile:
    """Bitta odamning (trek yoki sessiya) kiyim namunalari."""

    samples: list[AppearanceObs] = field(default_factory=list)
    roles: set[str] = field(default_factory=set)  # namunalar olingan kamera rollari

    def __len__(self) -> int:
        return len(self.samples)

    def add(self, obs: AppearanceObs, cfg: AppearanceSettings, role: str = "general") -> bool:
        if obs.quality < cfg.add_quality:
            return False
        for i, s in enumerate(self.samples):
            if s.view == obs.view and s.full_body == obs.full_body:
                sim = _cos(s.vec_upper, obs.vec_upper)
                if sim is not None and sim >= cfg.add_max_similar:
                    if obs.quality > s.quality:  # takror: sifatlirog'ini qoldiramiz
                        self.samples[i] = obs
                        return True
                    return False
        self.samples.append(obs)
        self.roles.add(role)
        if len(self.samples) > cfg.max_samples:
            # rakurslar xilma-xilligini saqlab, eng past sifatlisini chiqaramiz
            views = {}
            for s in self.samples:
                views[s.view] = views.get(s.view, 0) + 1
            worst = min(
                (s for s in self.samples if views[s.view] > 1 or len(views) == len(self.samples)),
                key=lambda s: s.quality,
            )
            self.samples = [s for s in self.samples if s is not worst]
        return True

    def best(self, obs: AppearanceObs, upper_only: bool, cfg: AppearanceSettings) -> Score | None:
        best: Score | None = None
        for s in self.samples:
            sc = compare(obs, s, upper_only, cfg.reid_weight, cfg.color_veto)
            if sc is not None and (best is None or sc.total > best.total):
                best = sc
        return best

    def similarity(self, other: Profile, upper_only: bool, cfg: AppearanceSettings) -> Score | None:
        """Ikki profil: har namuna uchun eng yaxshi moslik, ularning o'rtachasi (bitta tasodifiy
        o'xshash kadr qarorni hal qilmasin)."""
        scores = [sc for s in self.samples if (sc := other.best(s, upper_only, cfg))]
        if not scores:
            return None
        scores.sort(key=lambda x: -x.total)
        top = scores[: max(1, (len(scores) + 1) // 2)]  # yaxshi yarmi (rakurs farqi)
        n = len(top)
        return Score(
            sum(s.total for s in top) / n, sum(s.reid for s in top) / n,
            sum(s.color for s in top) / n, upper_only,
        )  # fmt: skip


@dataclass
class Ranked:
    key: object
    score: Score


@dataclass
class AppearanceDecision:
    key: object | None
    score: float
    second: float
    accepted: bool
    ranked: list[Ranked]


def rank(
    query: Profile, candidates: dict[object, tuple[Profile, bool]], cfg: AppearanceSettings
) -> AppearanceDecision:
    """candidates: kalit -> (profil, faqat_ustki). Eng yaxshisi chegara va farq bilan."""
    ranked = []
    for key, (prof, upper_only) in candidates.items():
        if not len(prof):
            continue
        sc = query.similarity(prof, upper_only, cfg)
        if sc is not None:
            ranked.append(Ranked(key, sc))
    ranked.sort(key=lambda r: -r.score.total)
    if not ranked:
        return AppearanceDecision(None, 0.0, 0.0, False, [])
    best = ranked[0].score.total
    second = ranked[1].score.total if len(ranked) > 1 else 0.0
    enough = len(query) >= cfg.samples_to_decide
    ok = enough and best >= cfg.threshold and best - second >= cfg.margin
    return AppearanceDecision(ranked[0].key, best, second, ok, ranked)
