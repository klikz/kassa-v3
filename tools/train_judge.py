"""Pul / salomlashish taxmini (`app/desk/judge.py`) og'irliklarini belgilardan o'qitish.

Belgilar: Telegram tugmalari va panel (hodisa turi `money_transfer` yoki `handshake` va belgilagan
kishi ma'lum). O'lchovlar hodisada saqlangan (`data.judge.measures`). Bittasini chiqarib tekshirish
(leave-one-out) bilan chegaralar tanlanadi: salomlashishning ko'pi bilan 3% i pul deb, pulning ko'pi
bilan 3% i salomlashish deb atalsin; qolgani noaniq.

    uv run python -m tools.train_judge                 # hisobot
    uv run python -m tools.train_judge --save          # models/judge/vN (yoqilmaydi)
    uv run python -m tools.train_judge --activate vN   # yoqish (desk qayta ishga tushirilsin)
    uv run python -m tools.train_judge --import-from <cv_grok>/models/kassa/judge   # tayyori
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from app.desk.judge import FEATURES, Weights, vector

L2 = 0.05
MAX_SHAKE_AS_MONEY = 0.03
MAX_MONEY_AS_SHAKE = 0.03
MIN_LABELS = 30
MIN_EACH = 10
LABELS = {"money_transfer": "money", "handshake": "handshake"}


def root() -> Path:
    from app.vision.models import MODELS_DIR

    return MODELS_DIR / "judge"


def load_rows() -> list[tuple[str, dict]]:
    from sqlalchemy import select

    from app.storage.db import SessionLocal
    from app.storage.models import Event, EventReview, EventStatus, EventType

    with SessionLocal() as db:
        reviewed = select(EventReview.event_id).where(EventReview.correct.is_(True))
        rows = db.scalars(select(Event).where(
            Event.type.in_([EventType(t) for t in LABELS]), Event.id.in_(reviewed),
            Event.status != EventStatus.rejected).order_by(Event.at))  # fmt: skip
        out = []
        for e in rows:
            measures = ((e.data or {}).get("judge") or {}).get("measures") or {}
            side = next((s for s in ("cashier", "customer") if measures.get(s)), None)
            if side is not None:
                out.append((LABELS[e.type.value], measures[side]))
        return out


def fit(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    def loss(w: np.ndarray):
        z = x @ w[:-1] + w[-1]
        p = 1.0 / (1.0 + np.exp(-z))
        value = np.mean(np.logaddexp(0.0, z) - y * z) + L2 * np.sum(w[:-1] ** 2)
        g = np.r_[x.T @ (p - y) / len(y) + 2 * L2 * w[:-1], np.mean(p - y)]
        return value, g

    w = minimize(loss, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B").x
    return w[:-1], float(w[-1])


def bounds(p: np.ndarray, labels: list[str]) -> tuple[float, float]:
    """(pul uchun eng kam, salomlashish uchun eng ko'p ehtimol)."""
    shakes = np.sort([v for v, t in zip(p, labels, strict=True) if t == "handshake"])
    money = np.sort([v for v, t in zip(p, labels, strict=True) if t == "money"])
    a, b = int(MAX_SHAKE_AS_MONEY * len(shakes)), int(MAX_MONEY_AS_SHAKE * len(money))
    money_p = max(0.5, float(shakes[len(shakes) - 1 - a]) + 1e-6)
    return money_p, min(float(money[b]) - 1e-6, money_p)


def held_out(p: np.ndarray, labels: list[str], money_p: float, shake_p: float) -> dict:
    out = {}
    for label in ("money", "handshake"):
        v = np.array([x for x, t in zip(p, labels, strict=True) if t == label])
        out[label] = {"n": len(v), "money": int((v >= money_p).sum()),
                      "handshake": int((v <= shake_p).sum()),
                      "uncertain": int(((v > shake_p) & (v < money_p)).sum())}  # fmt: skip
    return out


def train(rows: list[tuple[str, dict]]) -> dict:
    labels = [t for t, _ in rows]
    x = np.array([vector(m) for _, m in rows], float)
    y = np.array([t == "money" for t in labels], float)
    mean, std = x.mean(0), x.std(0) + 1e-6
    z = (x - mean) / std
    p = np.zeros(len(y))
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        w, b = fit(z[keep], y[keep])
        p[i] = 1.0 / (1.0 + np.exp(-(z[i] @ w + b)))
    money_p, shake_p = bounds(p, labels)
    w, b = fit(z, y)
    return {
        "features": list(FEATURES), "mean": mean.tolist(), "std": std.tolist(),
        "weights": w.tolist(), "bias": b, "money_p": round(money_p, 4),
        "handshake_p": round(shake_p, 4), "trained_on": len(rows),
        "held_out": held_out(p, labels, money_p, shake_p),
    }  # fmt: skip


def next_version(folder: Path) -> str:
    used = [int(d.name[1:]) for d in folder.glob("v*") if d.name[1:].isdigit()]
    return f"v{1 + max(used, default=0)}"


def activate(folder: Path, version: str) -> None:
    Weights.load(folder / version / "weights.json")  # buzuq fayl yoqilmasin
    (folder / "active.json").write_text(json.dumps({"version": version}))


def import_from(src: Path, folder: Path) -> str:
    """cv_grok da o'qitilgan og'irliklarni olish (serverdan ko'chirilgan papka)."""
    version = json.loads((src / "active.json").read_text())["version"]
    target = next_version(folder)
    (folder / target).mkdir(parents=True)
    shutil.copyfile(src / version / "weights.json", folder / target / "weights.json")
    activate(folder, target)
    return target


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--activate", metavar="vN")
    ap.add_argument("--import-from", type=Path)
    a = ap.parse_args()
    if a.import_from:
        print(f"{import_from(a.import_from, root())} olindi va yoqildi")
        return
    if a.activate:
        activate(root(), a.activate)
        print(f"{a.activate} yoqildi: desk xizmatini qayta ishga tushiring")
        return
    rows = load_rows()
    n = {t: sum(x == t for x, _ in rows) for t in ("money", "handshake")}
    print(f"{len(rows)} belgilangan uchrashuv: {n['money']} pul, {n['handshake']} salomlashish")
    if len(rows) < MIN_LABELS or min(n.values()) < MIN_EACH:
        raise SystemExit(f"Yetarli emas: kamida {MIN_LABELS}, har biridan {MIN_EACH}")
    data = train(rows)
    print(json.dumps(data["held_out"], ensure_ascii=False, indent=2))
    print(f"pul: p >= {data['money_p']:.3f}, salomlashish: p <= {data['handshake_p']:.3f}")
    if a.save:
        version = next_version(root())
        (root() / version).mkdir(parents=True)
        data["version"] = version
        (root() / version / "weights.json").write_text(json.dumps(data, indent=1))
        print(f"saqlandi: {version}. Yoqish: tools.train_judge --activate {version}")


if __name__ == "__main__":
    main()
