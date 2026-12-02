"""Xodim kiyimi xotirasi: xodim yuzi ko'rinmaganda uni tanasi (kiyimi) bo'yicha topish uchun.

Xodim (rol mehmon emas) yuz bilan tanilgan paytda (yoki o'sha umumiy trekda yuz bilan tasdiqlangan
boshqa kamera ko'rinishi, masalan orqadan) uning kiyim profili `ttl_s` (standart 48 soat) davomida
eslab qolinadi; har kamera ko'rinishi alohida oraliqda yoziladi. Ertasi kuni ham shu kiyimda kelsa,
birinchi yuzigacha ham tanilishi mumkin. Xotirani xodim kuzatuvi ishlatadi
(`app/logic/stafftrack.py`): qayta topish, pol xaritasi orqali o'tish, sovuq start. Ikki xodim
o'xshash kiyimda bo'lsa (farq yetmasa) `match` hech kimni bermaydi.

Xotira Redis'da (`kassa3:staffwear`): vision qayta ishga tushsa ham saqlanadi.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.logic.appearance import AppearanceObs, AppearanceSettings, Profile

KEY = "kassa3:staffwear"
GUEST = "mehmon"


@dataclass
class WearConfig:
    ttl_s: float = 48 * 3600
    extra: float = 0.05  # kiyim chegarasiga qo'shiladi (yuzsiz tanish: qattiqroq)
    remember_every_s: float = 30.0
    max_samples: int = 24  # bir necha kamera va ko'rinish (old, yon, orqa)


@dataclass
class Worn:
    profile: Profile = field(default_factory=Profile)
    updated: float = 0.0  # oxirgi marta yuz bilan tasdiqlangan (unix vaqt)
    name: str = ""
    role: str = ""


def is_staff(role: str | None) -> bool:
    return role not in (None, "", GUEST)


class StaffWear:
    def __init__(self, cfg: WearConfig | None = None) -> None:
        self.cfg = cfg or WearConfig()
        self.people: dict[int, Worn] = {}
        self.last_seen: dict[tuple[int, str], float] = {}  # (xodim, manba) -> eslab qolish vaqti
        self.dirty = False

    def remember(self, person_id: int, prof: Profile | None, acfg: AppearanceSettings,
                 ts: float, name: str = "", role: str = "", key: str = "") -> None:  # fmt: skip
        """Yuz bilan tanilgan xodimning hozirgi kiyimi. `key`: manba (kamera) - har kamera
        ko'rinishi alohida oraliqda yoziladi."""
        if prof is None or not len(prof):
            return
        if ts - self.last_seen.get((person_id, key), -1e18) < self.cfg.remember_every_s:
            return
        self.last_seen[(person_id, key)] = ts
        w = self.people.get(person_id)
        if w is None or ts - w.updated > 6 * 3600:  # yangi kun (yoki kiyim almashgan): qaytadan
            w = self.people[person_id] = Worn()
        cfg = acfg.model_copy(update={"max_samples": self.cfg.max_samples})
        for s in prof.samples:
            w.profile.add(s, cfg, "cashier")
        w.updated, w.name, w.role = ts, name or w.name, role or w.role
        self.dirty = True

    def expire(self, ts: float) -> None:
        for pid in [p for p, w in self.people.items() if ts - w.updated > self.cfg.ttl_s]:
            del self.people[pid]
            self.dirty = True

    def match(self, prof: Profile | None, acfg: AppearanceSettings,
              exclude: set[int] | frozenset[int] = frozenset()
              ) -> tuple[int | None, float, float]:  # fmt: skip
        """(xodim yoki None, ball, keyingi xodim bali). Ustki kiyim bo'yicha."""
        if prof is None or len(prof) < acfg.samples_to_decide:
            return None, 0.0, 0.0
        scores = []
        for pid, w in self.people.items():
            if pid in exclude or not len(w.profile):
                continue
            sc = prof.similarity(w.profile, True, acfg)
            if sc is not None:
                scores.append((sc.total, pid))
        if not scores:
            return None, 0.0, 0.0
        scores.sort(reverse=True)
        best, pid = scores[0]
        second = scores[1][0] if len(scores) > 1 else 0.0
        if best < acfg.threshold + self.cfg.extra or best - second < acfg.margin:
            return None, best, second
        return pid, best, second

    # --- saqlash -----------------------------------------------------------------

    def dumps(self) -> str:
        return json.dumps({
            str(pid): {"updated": w.updated, "name": w.name, "role": w.role,
                       "samples": [_obs_out(s) for s in w.profile.samples]}
            for pid, w in self.people.items()
        }, separators=(",", ":"))  # fmt: skip

    def loads(self, raw: str | bytes | None) -> None:
        if not raw:
            return
        for pid, d in json.loads(raw).items():
            w = Worn(
                updated=float(d.get("updated", 0.0)), name=d.get("name", ""), role=d.get("role", "")
            )
            w.profile.samples = [_obs_in(s) for s in d.get("samples", [])]
            w.profile.roles = {"cashier"}
            self.people[int(pid)] = w

    def save(self, redis: Any) -> None:
        if redis is None or not self.dirty:
            return
        redis.set(KEY, self.dumps(), ex=int(self.cfg.ttl_s))
        self.dirty = False

    def load(self, redis: Any) -> None:
        if redis is not None:
            self.loads(redis.get(KEY))


def _arr(v: np.ndarray | None) -> list[float] | None:
    return None if v is None else [round(float(x), 5) for x in np.asarray(v).ravel()]


def _obs_out(s: AppearanceObs) -> dict[str, Any]:
    return {"vf": _arr(s.vec_full), "vu": _arr(s.vec_upper), "uc": _arr(s.upper_color),
            "lc": _arr(s.lower_color), "fb": s.full_body, "view": s.view, "q": s.quality,
            "cam": s.camera_id, "ts": s.ts}  # fmt: skip


def _obs_in(d: dict[str, Any]) -> AppearanceObs:
    def a(k):
        return None if d.get(k) is None else np.asarray(d[k], np.float32)

    return AppearanceObs(
        a("vf"), a("vu"), a("uc"), a("lc"), bool(d.get("fb")), d.get("view", ""),
        float(d.get("q", 0.0)), d.get("cam", ""), float(d.get("ts", 0.0)),
    )  # fmt: skip
