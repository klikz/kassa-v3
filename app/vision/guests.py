"""Vaqtinchalik mehmonlar: yangi yuz bazaga darhol yozilmaydi.

Notanish odam shunchaki kirib chiqsa undan hech narsa qolmasligi kerak. Yangi yuz xotirada manfiy
vaqtinchalik raqam bilan saqlanadi (tanish ishlayveradi, bir odam ikki marta ochilmaydi). Hodisasi
bo'lib sessiya yozilganda `desk` (yoki ishdan tashqari nazorat) shaxsni so'raydi: shundagina bazaga
"Mehmon #N" va yuz rasmlari yoziladi.

So'rov va javob Redis orqali: `kassa3:guest_requests` navbati -> `kassa3:guest:<raqam>`.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field

import numpy as np

REQUESTS = "kassa3:guest_requests"
ANSWER = "kassa3:guest:"
ANSWER_TTL_S = 86400
KEEP_S = 3 * 3600.0  # shuncha ko'rinmagan vaqtinchalik mehmon unutiladi
MAX_VECTORS = 12

_counter = itertools.count(1)


def new_id() -> int:
    """Jarayon qayta ishga tushganda ham takrorlanmaydigan manfiy raqam."""
    return -(int(time.time()) * 1000 + next(_counter) % 1000)


def ask(redis, temp_id: int) -> None:
    if redis is not None:
        redis.rpush(REQUESTS, temp_id)
        redis.expire(REQUESTS, 600)


def resolved(redis, temp_id: int) -> int | None:
    """Haqiqiy shaxs raqami; hali javob yo'q yoki shaxs unutilgan bo'lsa None."""
    raw = redis.get(f"{ANSWER}{temp_id}") if redis is not None else None
    return int(raw) if raw is not None and int(raw) > 0 else None


@dataclass
class Guest:
    temp_id: int
    last_ts: float
    # (kuzatuv, kamera, vektor): bazaga yozilganda saqlanadi
    samples: list[tuple[object, str, np.ndarray]] = field(default_factory=list)
    face_ids: list[int] = field(default_factory=list)
    person_id: int | None = None  # bazaga yozilgan bo'lsa


class Guests:
    def __init__(self) -> None:
        self.pending: dict[int, Guest] = {}

    def get(self, temp_id: int) -> Guest | None:
        return self.pending.get(temp_id)

    def open(self, ts: float) -> Guest:
        g = Guest(new_id(), ts)
        self.pending[g.temp_id] = g
        return g

    def expired(self, ts: float, held: set[int]) -> list[Guest]:
        """Uzoq ko'rinmagan (va hozir hech bir trekda emas) mehmonlar."""
        return [g for g in self.pending.values()
                if ts - g.last_ts > KEEP_S and g.temp_id not in held]  # fmt: skip

    def drop(self, temp_id: int) -> None:
        self.pending.pop(temp_id, None)
