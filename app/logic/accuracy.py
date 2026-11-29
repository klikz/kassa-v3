"""Aniqlik hisoboti (T6.4) va chegaralarni sozlash (T6.2) — operator belgilari asosida.

- Aniqlik = operator "to'g'ri" deb belgilagan hodisalar ulushi (hodisa turi va kamera bo'yicha,
  haftalik). Oxirgi hafta oldingi 4 hafta o'rtachasidan `drop_pp` foiz punktdan ko'p past
  bo'lsa (kamida `min_n` belgi) — pasayish ogohlantirishi.
- Chegara egri chizig'i: ishonch chegarasi `t` bo'lsa, qolgan hodisalarning to'g'ri ulushi
  (precision) va to'g'ri hodisalarning qancha qismi saqlanishi (topilgan haqiqiy hodisalarga
  nisbatan "recall"; o'tkazib yuborilganlar noma'lum).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta

from pydantic import BaseModel, Field

THRESHOLDS_KEY = "event_thresholds"


class EventThresholds(BaseModel):
    """{hodisa turi: {kamera yoki "*": chegara}}. Chegaradan past hodisa yoziladi, lekin
    `rejected` holatda va xabar yuborilmaydi."""

    values: dict[str, dict[str, float]] = Field(default_factory=dict)

    def get(self, kind: str, camera: str | None) -> float:
        per = self.values.get(kind, {})
        return float(per.get(camera or "", per.get("*", 0.0)))


@dataclass
class Review:
    kind: str
    camera: str | None
    at: datetime
    confidence: float
    correct: bool


def week_start(d: datetime) -> str:
    d = d.astimezone()
    return (d - timedelta(days=d.weekday())).strftime("%Y-%m-%d")


def report(reviews: list[Review], weeks: int, now: datetime, drop_pp: float = 15.0,
           min_n: int = 10) -> dict:  # fmt: skip
    """Jadval (tur x kamera), haftalik dinamika va pasayishlar."""
    week_keys = [week_start(now - timedelta(weeks=i)) for i in range(weeks - 1, -1, -1)]
    groups: dict[tuple[str, str], list[Review]] = defaultdict(list)
    for r in reviews:
        groups[(r.kind, r.camera or "—")].append(r)
    rows, drops = [], []
    for (kind, cam), rs in sorted(groups.items()):
        weekly = {k: [0, 0] for k in week_keys}
        for r in rs:
            wk = week_start(r.at)
            if wk in weekly:
                weekly[wk][0] += int(r.correct)
                weekly[wk][1] += 1
        series = [{"week": k, "correct": c, "total": n, "ratio": round(c / n, 3) if n else None}
                  for k, (c, n) in weekly.items()]  # fmt: skip
        total = len(rs)
        correct = sum(r.correct for r in rs)
        row = {"type": kind, "camera": cam, "total": total, "correct": correct,
               "ratio": round(correct / total, 3) if total else None, "weekly": series}  # fmt: skip
        last = series[-1]
        prev = [s for s in series[-5:-1] if s["total"]]
        if last["total"] >= min_n and prev:
            pc = sum(s["correct"] for s in prev)
            pn = sum(s["total"] for s in prev)
            if pn >= min_n and (pc / pn - last["ratio"]) * 100 >= drop_pp:
                row["drop"] = round((pc / pn - last["ratio"]) * 100, 1)
                drops.append({"type": kind, "camera": cam, "was": round(pc / pn, 3),
                              "now": last["ratio"], "week": last["week"]})  # fmt: skip
        rows.append(row)
    return {"weeks": week_keys, "rows": rows, "drops": drops}


def threshold_curve(reviews: list[Review], steps: int = 20) -> list[dict]:
    """Har chegara uchun: qoladigan hodisalar, precision, saqlanadigan to'g'ri ulush."""
    total_true = sum(r.correct for r in reviews)
    out = []
    for i in range(steps + 1):
        t = i / steps
        kept = [r for r in reviews if r.confidence >= t]
        tp = sum(r.correct for r in kept)
        out.append({
            "threshold": round(t, 3), "kept": len(kept),
            "precision": round(tp / len(kept), 3) if kept else None,
            "recall": round(tp / total_true, 3) if total_true else None,
        })  # fmt: skip
    return out


def suggest(curve: list[dict], min_recall: float = 0.9) -> float:
    """To'g'ri hodisalarning kamida `min_recall` qismi saqlanib, precision eng yuqori chegara."""
    ok = [c for c in curve if c["recall"] is not None and c["recall"] >= min_recall
          and c["precision"] is not None]  # fmt: skip
    if not ok:
        return 0.0
    best = max(ok, key=lambda c: (c["precision"], c["threshold"]))
    return best["threshold"]


ALERT_KEY = "accuracy_alerts"


class AlertState(BaseModel):
    sent: list[str] = Field(default_factory=list)  # "hafta|tur|kamera"


def check_drops(db, now: datetime | None = None) -> int:
    """Aniqlik keskin pasaygan bo'lsa Telegram'ga bir marta (hafta, tur, kamera bo'yicha) xabar.
    Qaytaradi: yangi ogohlantirishlar soni (commit chaqiruvchida)."""
    from html import escape

    from app.notify.telegram import enqueue
    from app.storage.settings import get_setting, put_setting
    from app.web.routes.accuracy import load_reviews

    now = now or datetime.now().astimezone()
    rep = report(load_reviews(db, now - timedelta(weeks=6)), 6, now)
    st = get_setting(db, ALERT_KEY, AlertState)
    new = 0
    for d in rep["drops"]:
        key = f"{d['week']}|{d['type']}|{d['camera']}"
        if key in st.sent:
            continue
        text = (f"📉 <b>Aniqlik pasaydi</b>\nHodisa: {escape(d['type'])}, kamera: "
                f"{escape(str(d['camera']))}\nOldingi 4 hafta: {d['was'] * 100:.0f}% -> "
                f"shu hafta: {d['now'] * 100:.0f}% (operator belgilari bo'yicha)")  # fmt: skip
        enqueue(db, text)
        st.sent = [*st.sent, key][-200:]
        new += 1
    if new:
        put_setting(db, ALERT_KEY, st)
    return new
