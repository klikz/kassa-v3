"""Qo'l uchrashuvi harakatidan hukm: pul uzatildimi yoki qo'l berib so'rashildimi.

cv_grok `kassa/judge.py` g'oyasi: rasm modelisiz, qo'llarning o'zidan - qanchalik yaqinlashgani,
qancha ushlab turilgani, o'ng qo'l o'ng qo'lgami, yuqori-pastga silkitildimi. Bizda faqat 17 tana
nuqtasi bor (kaft nuqtalari yo'q), shuning uchun belgilar bilaklardan hisoblanadi:

- `gap`: ikki odam bilaklari orasidagi eng kichik masofa (yelka eniga nisbatan);
- `held`: bilaklar `NEAR` dan yaqin turgan vaqt (s);
- `touch`: oynadagi kadrlardan `TOUCH` dan yaqin bo'lganlari ulushi;
- `shakes`: yaqin turganda bilaklar o'rtasi yuqori-pastga necha marta qaytgani (silkitish);
- `right_right`: yaqin kadrlarda eng yaqin bilaklar ikkalasining ham o'ng qo'li bo'lgani ulushi.

O'qitilgan og'irliklar bo'lmaguncha (yoki ular "noaniq" desa) qo'l berib so'rashish qoida
bilan aniqlanadi (`greeting`): o'ng qo'l o'ng qo'lga, bilaklar tegib, yarim soniyadan bir necha
soniyagacha ushlab turilgan va silkitilgan yoki mijoz endigina kelgan (salomlashish).

Og'irliklar (`MotionWeights`) belgilangan uchrashuvlarda logistik regressiya bilan o'qitiladi
(`tools/train_hand_motion.py`) va sozlamalarda saqlanadi. Hukm ehtiyotkor: noto'g'ri "pul"
so'rashishni pul hodisasiga aylantiradi, shuning uchun ehtimol aniq bo'lmasa "noaniq".
Kadrlar: `(vaqt, [(trek, rol, nuqtalar (17,3))])`, nuqtalar istalgan birlikda (nisbat olinadi).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel

SETTINGS_KEY = "hand_motion"
FEATURES = ("gap", "held", "touch", "shakes", "right_right")
NEAR = 0.6  # yelka eniga nisbatan: "yaqin"
TOUCH = 0.35
SHAKE_AMP = 0.08  # silkitish: kamida shuncha (yelka eniga nisbatan) yurib qaytish
PAD_S = 1.0
GREET_RIGHT = 0.6  # yaqin kadrlarning shuncha qismida o'ng qo'l o'ng qo'lga
GREET_HELD = (0.5, 6.0)  # s: qisqa tegish uzatish, juda uzoq - boshqa narsa
GREET_ARRIVAL_S = 30.0  # mijoz kelganidan keyin shu vaqt ichidagi qo'l berish - salomlashish
L_SH, R_SH, L_WR, R_WR = 5, 6, 9, 10
KP_THR = 0.3

Frame = tuple[float, Sequence[tuple[int, str | None, np.ndarray]]]


def _scale(k: np.ndarray) -> float | None:
    if min(k[L_SH, 2], k[R_SH, 2]) < KP_THR:
        return None
    return float(np.linalg.norm(k[L_SH, :2] - k[R_SH, :2])) or None


def _closest(a: np.ndarray, b: np.ndarray) -> tuple[float, bool, np.ndarray] | None:
    """(masofa / yelka eni, ikkalasi o'ng qo'lmi, o'rta nuqta / yelka eni)."""
    sa, sb = _scale(a), _scale(b)
    if sa is None and sb is None:
        return None
    scale = np.mean([s for s in (sa, sb) if s])
    best = None
    for i in (L_WR, R_WR):
        for j in (L_WR, R_WR):
            if a[i, 2] < KP_THR or b[j, 2] < KP_THR:
                continue
            d = float(np.linalg.norm(a[i, :2] - b[j, :2])) / scale
            if best is None or d < best[0]:
                mid = (a[i, :2] + b[j, :2]) / 2 / scale
                best = (d, i == R_WR and j == R_WR, mid)
    return best


def pick_pair(frames: Sequence[Frame], at: float) -> tuple[int, int] | None:
    """`at` atrofida bilaklari eng yaqin kelgan ikki trek."""
    best = None
    for ts, people in frames:
        if abs(ts - at) > PAD_S:
            continue
        for x in range(len(people)):
            for y in range(x + 1, len(people)):
                c = _closest(np.asarray(people[x][2]), np.asarray(people[y][2]))
                if c is not None and (best is None or c[0] < best[0]):
                    best = (c[0], people[x][0], people[y][0])
    return None if best is None else (best[1], best[2])


def _reversals(ys: list[float], amp: float) -> int:
    """Qator kamida `amp` yurgandan keyin necha marta orqaga qaytgani."""
    if len(ys) < 3:
        return 0
    turns, direction, extreme = 0, 0, ys[0]
    for y in ys[1:]:
        if direction == 0:
            if abs(y - extreme) >= amp:
                direction, extreme = (1 if y > extreme else -1), y
        elif (y - extreme) * direction > 0:
            extreme = y  # shu yo'nalishda davom etyapti
        elif abs(y - extreme) >= amp:
            turns, direction, extreme = turns + 1, -direction, y
    return turns


def features(frames: Sequence[Frame], start: float, end: float,
             pair: tuple[int, int] | None = None) -> dict[str, float] | None:  # fmt: skip
    """Uchrashuv belgilari (`FEATURES`); juft topilmasa None."""
    window = [(ts, p) for ts, p in sorted(frames, key=lambda f: f[0])
              if start - PAD_S <= ts <= end + PAD_S]  # fmt: skip
    pair = pair or pick_pair(window, (start + end) / 2)
    if pair is None:
        return None
    series = []
    for ts, people in window:
        by = {tid: np.asarray(k) for tid, _r, k in people}
        if pair[0] in by and pair[1] in by and (c := _closest(by[pair[0]], by[pair[1]])):
            series.append((ts, *c))
    if len(series) < 2:
        return None
    ds = np.array([s[1] for s in series])
    ts = np.array([s[0] for s in series])
    near = ds < NEAR
    dt = np.diff(ts, append=ts[-1])
    near_ys = [float(s[3][1]) for s, n in zip(series, near, strict=True) if n]
    rr = [s[2] for s, n in zip(series, near, strict=True) if n]
    return {
        "gap": round(float(ds.min()), 3),
        "held": round(float(dt[near].sum()), 2),
        "touch": round(float((ds < TOUCH).mean()), 3),
        "shakes": float(_reversals(near_ys, SHAKE_AMP)),
        "right_right": round(float(np.mean(rr)) if rr else 0.0, 3),
    }


def touched(f: dict[str, float]) -> bool:
    """Bilaklar haqiqatan uchrashgan (tegib, kamida bir necha kadr)."""
    return f["gap"] <= TOUCH and f["held"] >= 0.3


def greeting(f: dict[str, float], since_arrival_s: float | None = None) -> bool:
    """Qo'l berib so'rashish: o'ng qo'l o'ng qo'lga, tegib, ushlab turilgan; silkitilgan yoki
    mijoz endigina kelgan. Pul ham o'ng qo'l bilan uzatiladi, shuning uchun vaqt yoki silkitish
    sharti shart; aniq emas bo'lsa hodisa oddiy qo'l kontakti bo'lib qoladi."""
    if f["right_right"] < GREET_RIGHT or f["gap"] > TOUCH:
        return False
    if not GREET_HELD[0] <= f["held"] <= GREET_HELD[1]:
        return False
    fresh = since_arrival_s is not None and since_arrival_s <= GREET_ARRIVAL_S
    return f["shakes"] >= 1 or fresh


class MotionWeights(BaseModel):
    """Logistik regressiya: p(pul) = sigmoid(bias + coef · (x - mean) / std)."""

    mean: list[float] = []
    std: list[float] = []
    coef: list[float] = []
    bias: float = 0.0
    money_p: float = 0.8  # shundan yuqori - pul
    handshake_p: float = 0.2  # shundan past - qo'l berish
    trained_on: int = 0
    accuracy: float = 0.0  # kesishgan tekshiruvda

    @property
    def ready(self) -> bool:
        return len(self.coef) == len(FEATURES)

    def p_money(self, f: dict[str, float]) -> float:
        x = (np.array([f[k] for k in FEATURES]) - self.mean) / np.maximum(self.std, 1e-6)
        return float(1 / (1 + np.exp(-(self.bias + x @ np.array(self.coef)))))

    def verdict(self, f: dict[str, float]) -> tuple[str, float]:
        """("money" | "handshake" | "uncertain", p(pul))."""
        p = self.p_money(f)
        if p >= self.money_p:
            return "money", p
        if p <= self.handshake_p:
            return "handshake", p
        return "uncertain", p


def fit(x: np.ndarray, y: np.ndarray, l2: float = 0.1, steps: int = 3000, lr: float = 0.1
        ) -> MotionWeights:  # fmt: skip
    """`x` (N, len(FEATURES)), `y` 1 = pul, 0 = qo'l berish. Sinflar muvozanatlanadi."""
    mean, std = x.mean(0), np.maximum(x.std(0), 1e-6)
    z = (x - mean) / std
    w, b = np.zeros(z.shape[1]), 0.0
    pos = max(float(y.mean()), 1e-6)
    sw = np.where(y == 1, 0.5 / pos, 0.5 / max(1 - pos, 1e-6))
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(z @ w + b)))
        g = sw * (p - y)
        w -= lr * (z.T @ g / len(y) + l2 * w / len(y))
        b -= lr * g.mean()
    return MotionWeights(mean=mean.tolist(), std=std.tolist(), coef=w.tolist(), bias=float(b),
                         trained_on=len(y))  # fmt: skip
