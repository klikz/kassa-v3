"""Ehtimoliy xodim: kassir joyida uzoq turgan, lekin hali "mehmon" deb turgan shaxs.

Pol xaritasi bosqichi (`app/vision/floor.py`) yuzidan tanilgan mehmon kassa stolining kassir
tomonida qancha turganini sanaydi (`SeatTally`) va Redisga kunlik yig'indi yozadi
(`kassa3:staff_hint:<sana>`, shaxs -> soniya). Panel (`/api/persons/staff-suggestions`) oxirgi
`DAYS` kun yig'indisi `MIN_SECONDS` dan oshganlarni "kassir bo'lishi mumkin" deb taklif qiladi.
Admin tasdiqlamaguncha hech narsa o'zgarmaydi (rol faqat qo'lda beriladi).
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

KEY = "kassa3:staff_hint:"
DAYS = 7
MIN_SECONDS = 600.0  # kamida 10 daqiqa kassir joyida
MAX_DT = 1.0  # kadrlar orasidagi uzilish shundan katta bo'lsa hisoblanmaydi
FLUSH_S = 30.0


class SeatTally:
    """Shaxs -> kassir tomonida turgan soniyalar (yozilmagan qismi)."""

    def __init__(self) -> None:
        self.pending: dict[int, float] = {}
        self.last: dict[int, float] = {}
        self.flushed = 0.0

    def step(self, ts: float, seated: set[int]) -> None:
        for pid in seated:
            prev = self.last.get(pid)
            if prev is not None and 0 < ts - prev <= MAX_DT:
                self.pending[pid] = self.pending.get(pid, 0.0) + ts - prev
            self.last[pid] = ts
        for pid in [p for p in self.last if p not in seated]:
            del self.last[pid]

    def flush(self, redis: Any, ts: float, today: date | None = None) -> None:
        if redis is None or ts - self.flushed < FLUSH_S or not self.pending:
            return
        self.flushed = ts
        key = KEY + (today or date.today()).isoformat()
        pipe = redis.pipeline(transaction=False)
        for pid, sec in self.pending.items():
            pipe.hincrbyfloat(key, str(pid), round(sec, 1))
        pipe.expire(key, (DAYS + 1) * 86400)
        pipe.execute()
        self.pending.clear()


def totals(redis: Any, today: date | None = None, days: int = DAYS) -> dict[int, dict]:
    """Oxirgi `days` kun: shaxs -> {"seconds", "days"}."""
    today = today or date.today()
    out: dict[int, dict] = {}
    for i in range(days):
        raw = redis.hgetall(KEY + (today - timedelta(days=i)).isoformat()) or {}
        for k, v in raw.items():
            pid = int(k.decode() if isinstance(k, bytes) else k)
            r = out.setdefault(pid, {"seconds": 0.0, "days": 0})
            r["seconds"] += float(v)
            r["days"] += 1
    return out
