"""Xodim kuzatuvi: yuz bo'yicha tanilgan xodimni yuzi ko'rinmaganda ham tanasi bo'yicha ushlab
turish (modelga va bazaga bog'liq emas).

Kassir ko'pincha pastga qaraydi yoki yon tomoni bilan o'tiradi, mijoz kamerasi esa uni faqat
orqadan ko'radi: yuz kamdan-kam ko'rinadi. Shuning uchun xodim kamera trekiga **qulflanadi**:

- Qulf manbalari:
  1. `YUZ`: trekning o'z yuz qarori xodim (rol mehmon emas).
  2. Qayta topish: shu kamerada xodim qulflangan trek uzilgan (to'silish, engashish, o'rnidan
     turish); `reacquire_s` ichida o'sha joy yaqinida paydo bo'lgan yangi trekning ustki kiyimi
     xodimnikiga `body_ok` dan o'xshash bo'lsa.
  3. Pol xaritasi: trek bog'langan umumiy trekda boshqa kamerada shu xodim qulflangan va
     kiyimi mos (yoki trek umumiy trekka `bind_s` dan beri barqaror bog'langan).
  4. Kiyim xotirasi (sovuq start): stolning kassir tomonida `cold_dwell_s` turgan ismsiz trek
     kiyimi bitta xodimga aniq mos kelsa (`app/logic/staffwear.py`).
- Qulf yopishqoq: trek tirik ekan saqlanadi. Faqat quyidagilar ochadi: trekda boshqa shaxsning
  yuz qarori; xodim yuz qarorining bekor qilinishi; ketma-ket `bad_checks` marta trekning oxirgi
  kiyim namunalari qulf paytidagi namunalariga ham, xodim xotirasiga ham o'xshamasligi (trek
  boshqa odamga o'tib ketgan); shu kamerada o'sha xodim yuzi bilan boshqa trekda chiqishi.
- Bir kamerada bir xodim faqat bitta trekda. Qulf faqat ism (`TANA`) beradi: yuz holati treklar
  orasida ko'chmaydi (`app/logic/faces.py`).
- Yuz bilan qulflangan trek kiyimi xotiraga yoziladi; boshqa kamera ko'rinishi (masalan
  orqadan) faqat o'sha umumiy trekda shu paytda yuz bilan tasdiqlangan bo'lsa yoziladi.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from app.logic.appearance import AppearanceSettings, Profile
from app.logic.staffwear import StaffWear, is_staff

METHOD = "TANA"
SETTINGS_KEY = "staff"
FRESH_S = 1.0  # boshqa kamera holati shuncha yangi bo'lsa ishlatiladi (paketlar orasida)


class StaffSettings(BaseModel):
    reacquire_s: float = Field(default=30, ge=0, le=600)  # uzilgandan keyin qayta topish muddati
    near: float = Field(default=0.15, ge=0.01, le=1)  # yo'qolgan joyga yaqinlik (kadr eni ulushi)
    body_ok: float = Field(default=0.60, ge=0.2, le=1)  # tana (ustki kiyim) o'xshashligi
    body_margin: float = Field(default=0.04, ge=0, le=0.5)  # boshqa xodimdan farq
    body_bad: float = Field(default=0.45, ge=0, le=1)  # shundan past: boshqa odam
    bad_checks: int = Field(default=3, ge=1, le=30)
    check_every_s: float = Field(default=1.0, ge=0.1, le=30)
    bind_s: float = Field(default=3.0, ge=0, le=60)  # pol xaritasi bog'lanishi barqarorligi
    cold_dwell_s: float = Field(default=2.0, ge=0, le=60)
    cold_extra: float = Field(default=0.05, ge=0, le=0.3)  # kiyim chegarasiga (yuzsiz tanish)


@dataclass
class View:
    """Bitta kamera treki (shu sikl)."""

    camera: str
    track_id: int
    center: np.ndarray  # ramka markazi, kadr eniga nisbiy (x/w, y/w)
    visible: bool  # shu kadrda aniqlangan (bashorat emas)
    person: dict[str, Any] | None = None  # trekdagi yorliq (YUZ va h.k.)
    revoked: int | None = None  # shu siklda bekor qilingan yuz qarori
    profile: Profile | None = None  # kiyim profili
    gid: int | None = None  # pol xaritasidagi umumiy trek
    side: str | None = None  # stolning qaysi tomonida (cashier/customer)
    crowded: bool = False  # umumiy trek yonida boshqa odam bor

    @property
    def key(self) -> tuple[str, int]:
        return (self.camera, self.track_id)


@dataclass(eq=False)  # numpy maydonlar: taqqoslash identifikator bo'yicha
class Lock:
    person_id: int
    name: str
    role: str
    how: str  # yuz | qayta | pol | kiyim
    since: float
    seen: float  # oxirgi marta kadrda ko'ringan
    conf: float
    center: np.ndarray  # oxirgi ko'ringan joyi (kadr eniga nisbiy)
    anchor: list = field(default_factory=list)  # qulf paytidagi kiyim namunalari
    bad: int = 0
    checked: float = float("-inf")
    gid: int | None = None  # oxirgi umumiy trek (pol xaritasi)


@dataclass(eq=False)
class Lost:
    camera: str
    person_id: int
    center: np.ndarray
    ts: float
    anchor: list


def _recent(p: Profile | None, n: int = 2) -> Profile | None:
    if p is None or not len(p):
        return None
    out = Profile(sorted(p.samples, key=lambda s: s.ts)[-n:])
    out.roles = set(p.roles)
    return out


class StaffTracker:
    def __init__(self, wear: StaffWear | None = None, cfg: StaffSettings | None = None) -> None:
        self.wear = wear or StaffWear()
        self.cfg = cfg or StaffSettings()
        self.locks: dict[tuple[str, int], Lock] = {}
        self.lost: list[Lost] = []
        self.bound: dict[tuple[str, int], tuple[int, float]] = {}  # trek -> (gid, qachondan)
        self.dwell: dict[tuple[str, int], float] = {}  # kassir tomonida qachondan
        self.people: dict[int, tuple[str, str]] = {}  # xodim -> (ism, rol)
        self.faced: dict[int, tuple[int, float]] = {}  # umumiy trek -> (yuzdan xodim, qachon)
        self.stats = dict.fromkeys(("yuz", "qayta", "pol", "kiyim", "dropped"), 0)

    # --- kiyim o'xshashligi ---------------------------------------------------------

    def _body(self, pid: int, prof: Profile | None, acfg: AppearanceSettings,
              anchor: list | None = None) -> float | None:  # fmt: skip
        """Trek kiyimi xodimga qanchalik o'xshaydi (xotira yoki qulf paytidagi namunalar)."""
        if prof is None or not len(prof):
            return None
        best = None
        refs = []
        w = self.wear.people.get(pid)
        if w is not None and len(w.profile):
            refs.append(w.profile)
        if anchor:
            refs.append(Profile(list(anchor)))
        for ref in refs:
            sc = prof.similarity(ref, True, acfg)
            if sc is not None and (best is None or sc.total > best):
                best = sc.total
        return best

    def _second(self, pid: int, prof: Profile | None, acfg: AppearanceSettings) -> float:
        """Boshqa xodimlarga eng yuqori o'xshashlik (xotiradagi)."""
        out = 0.0
        for other, w in self.wear.people.items():
            if other == pid or not len(w.profile) or prof is None or not len(prof):
                continue
            sc = prof.similarity(w.profile, True, acfg)
            if sc is not None:
                out = max(out, sc.total)
        return out

    def _who(self, pid: int) -> tuple[str, str]:
        if pid in self.people:
            return self.people[pid]
        w = self.wear.people.get(pid)
        return (w.name, w.role) if w is not None else (f"#{pid}", "kassir")

    # --- asosiy sikl ----------------------------------------------------------------

    def step(self, views: list[View], ts: float, acfg: AppearanceSettings) -> dict:
        """Barcha kameralar treklari. Qaytaradi: {(kamera, trek): Lock}."""
        cfg = self.cfg
        self.lost = [x for x in self.lost if ts - x.ts <= cfg.reacquire_s]
        by_key = {v.key: v for v in views}
        cams = {v.camera for v in views}  # paketda hamma kamera bo'lmasligi mumkin
        for v in views:
            p = v.person or {}
            if (
                v.gid is not None
                and p.get("method") == "YUZ"
                and is_staff(p.get("role"))
                and p.get("person_id") is not None
            ):
                self.faced[v.gid] = (int(p["person_id"]), ts)
        self.faced = {g: x for g, x in self.faced.items() if ts - x[1] <= FRESH_S}
        for v in views:
            g = self.bound.get(v.key)
            if v.gid is None:
                self.bound.pop(v.key, None)
            elif g is None or g[0] != v.gid:
                self.bound[v.key] = (v.gid, ts)
        # 1. yuz: har doim ustun
        for v in views:
            p = v.person or {}
            lk = self.locks.get(v.key)
            if p.get("method") == "YUZ" and p.get("person_id") is not None:
                pid = int(p["person_id"])
                if not is_staff(p.get("role")):
                    self._drop(v.key, "boshqa yuz")
                    continue
                self.people[pid] = (p.get("name") or f"#{pid}", p.get("role") or "")
                if lk is None or lk.person_id != pid:
                    self._lock(v, pid, "yuz", ts, float(p.get("conf") or 0.0), acfg)
                else:
                    lk.how, lk.conf = "yuz", float(p.get("conf") or lk.conf)
            elif lk is not None and v.revoked == lk.person_id:
                self._drop(v.key, "yuz bekor")
        # shu kamerada yuz bilan tasdiqlangan xodim boshqa trekda bo'lsa, o'sha yerda qoladi
        faced = {(v.camera, int(v.person["person_id"])): v.key for v in views
                 if v.person and v.person.get("method") == "YUZ"
                 and v.person.get("person_id") is not None}  # fmt: skip
        for key, lk in list(self.locks.items()):
            holder = faced.get((key[0], lk.person_id))
            if holder is not None and holder != key:
                self._drop(key, "yuz boshqa trekda")
        # 2. tana izchilligi (yuzsiz qulflar)
        for key, lk in list(self.locks.items()):
            v = by_key.get(key)
            if v is None:
                continue
            lk.gid = v.gid
            if v.visible:
                lk.seen, lk.center = ts, v.center
            if self._has_face(v, lk.person_id) or ts - lk.checked < cfg.check_every_s:
                continue
            lk.checked = ts
            sim = self._body(lk.person_id, _recent(v.profile), acfg, lk.anchor)
            if sim is None:
                continue
            lk.bad = lk.bad + 1 if sim < cfg.body_bad else 0
            if lk.bad >= cfg.bad_checks:
                self._drop(key, "kiyim boshqa")
        # 3. qulfsiz treklar
        held = {(k[0], lk.person_id): k for k, lk in self.locks.items()}
        gid_locks: dict[int, tuple[Lock, str]] = {}  # boshqa paketdagi kamera ham (yangi bo'lsa)
        for key, lk in self.locks.items():
            if lk.gid is not None and ts - lk.seen <= FRESH_S:
                gid_locks.setdefault(lk.gid, (lk, key[0]))
        for v in views:
            if v.key in self.locks or not v.visible:
                continue
            p = v.person or {}
            if p.get("method") == "YUZ":
                continue  # yuzi boshqa shaxs (xodim bo'lsa 1-qadamda qulflangan)
            self._acquire(v, ts, acfg, held, gid_locks, by_key)
        self.dwell = {k: t for k, t in self.dwell.items() if k in by_key or k[0] not in cams}
        self.bound = {k: g for k, g in self.bound.items() if k in by_key or k[0] not in cams}
        self._learn(views, ts, acfg)
        return {k: lk for k, lk in self.locks.items() if k in by_key}

    @staticmethod
    def _has_face(v: View, pid: int) -> bool:
        p = v.person or {}
        return p.get("method") == "YUZ" and p.get("person_id") == pid

    def _acquire(self, v: View, ts: float, acfg: AppearanceSettings, held: dict,
                 gid_locks: dict, by_key: dict) -> None:  # fmt: skip
        cfg = self.cfg

        def free(pid: int) -> bool:
            return held.get((v.camera, pid)) is None

        # a) qayta topish: shu kamerada uzilgan qulf (yoki treki ko'rinmay qolgan qulf: tracker
        # o'sha odamga yangi ID bergan) o'sha joy yaqinida, kiyimi mos
        lost: list[tuple[Lost, tuple[str, int] | None]] = [
            (x, None) for x in self.lost if x.camera == v.camera and free(x.person_id)
        ]
        for k, lk in self.locks.items():
            other = by_key.get(k)
            if k[0] == v.camera and other is not None and not other.visible and ts - lk.seen >= 0.5:
                lost.append((Lost(k[0], lk.person_id, lk.center, lk.seen, lk.anchor), k))
        cands = []
        for x, k in lost:
            if float(np.linalg.norm(x.center - v.center)) > cfg.near:
                continue
            sim = self._body(x.person_id, v.profile, acfg, x.anchor)
            if sim is not None and sim >= cfg.body_ok:
                cands.append((sim, x, k))
        if cands:
            cands.sort(key=lambda c: -c[0])
            sim, x, k = cands[0]
            rival = max((c[0] for c in cands[1:] if c[1].person_id != x.person_id), default=0.0)
            rival = max(rival, self._second(x.person_id, v.profile, acfg))
            if sim - rival >= cfg.body_margin:
                if k is None:
                    self.lost = [y for y in self.lost if y is not x]
                else:
                    self._drop(k, "ko'chdi")
                self._lock(v, x.person_id, "qayta", ts, sim, acfg, x.anchor)
                held[(v.camera, x.person_id)] = v.key
                return
        # b) pol xaritasi: o'sha umumiy trekda boshqa kamerada qulflangan xodim
        if v.gid is not None and v.gid in gid_locks:
            lk, src = gid_locks[v.gid]
            if src != v.camera and free(lk.person_id):
                sim = self._body(lk.person_id, v.profile, acfg, lk.anchor)
                since = self.bound.get(v.key, (v.gid, ts))[1]
                stable = ts - since >= cfg.bind_s and not v.crowded
                body = sim is not None and sim >= cfg.body_ok
                if body or (stable and (sim is None or sim >= cfg.body_bad)):
                    self._lock(v, lk.person_id, "pol", ts, sim or lk.conf, acfg)
                    held[(v.camera, lk.person_id)] = v.key
                    return
        # c) kiyim xotirasi: kassir tomonida turgan ismsiz trek
        if v.side != "cashier":
            self.dwell.pop(v.key, None)
            return
        since = self.dwell.setdefault(v.key, ts)
        if ts - since < cfg.cold_dwell_s or (v.person or {}).get("person_id") is not None:
            return
        wcfg = acfg.model_copy(update={"threshold": acfg.threshold + cfg.cold_extra
                                       - self.wear.cfg.extra})  # fmt: skip
        pid, sc, _second = self.wear.match(v.profile, wcfg)
        if pid is not None and free(pid):
            self._lock(v, pid, "kiyim", ts, sc, acfg)
            held[(v.camera, pid)] = v.key

    def _lock(self, v: View, pid: int, how: str, ts: float, conf: float,
              acfg: AppearanceSettings, anchor: list | None = None) -> None:  # fmt: skip
        name, role = self._who(pid)
        own = list(v.profile.samples) if v.profile is not None else []
        self.locks[v.key] = Lock(pid, name, role, how, ts, ts, round(float(conf), 3),
                                 np.asarray(v.center, float),
                                 own or list(anchor or []), gid=v.gid)  # fmt: skip
        self.stats["yuz" if how == "yuz" else how] += 1

    def _drop(self, key: tuple[str, int], _why: str) -> None:
        if self.locks.pop(key, None) is not None:
            self.stats["dropped"] += 1

    def _learn(self, views: list[View], ts: float, acfg: AppearanceSettings) -> None:
        """Kiyim xotirasi: yuz bilan qulflangan trekdan; boshqa kamera ko'rinishi esa umumiy
        trekda shu paytda yuz bilan tasdiqlangan, yonida boshqa odam yo'q bo'lsa (qulfsiz ham:
        orqa ko'rinish xotirada bo'lmasa qulf ham bo'lmaydi). Qulf bo'lmasa bog'lanish barqaror
        bo'lishi kerak."""
        for v in views:
            if v.profile is None or not len(v.profile):
                continue
            lk = self.locks.get(v.key)
            if lk is not None and self._has_face(v, lk.person_id):
                self.wear.remember(lk.person_id, v.profile, acfg, ts, lk.name, lk.role,
                                   key=v.camera)  # fmt: skip
                continue
            if v.gid is None or v.gid not in self.faced or v.crowded:
                continue
            pid = self.faced[v.gid][0]
            if lk is not None and lk.person_id != pid:
                continue
            if lk is None:
                if (v.person or {}).get("method") == "YUZ":
                    continue  # boshqa odamning yuzi
                since = self.bound.get(v.key, (v.gid, ts))[1]
                if ts - since < self.cfg.bind_s:
                    continue
            name, role = self._who(pid)
            self.wear.remember(pid, v.profile, acfg, ts, name, role, key=v.camera)

    def forget(self, camera_id: str, track_id: int, ts: float, center: np.ndarray | None) -> None:
        """Kamera treki tugadi: qulf "yo'qolgan" ro'yxatiga (qayta topish uchun)."""
        key = (camera_id, track_id)
        lk = self.locks.pop(key, None)
        self.bound.pop(key, None)
        self.dwell.pop(key, None)
        if lk is not None and center is not None:
            self.lost.append(Lost(camera_id, lk.person_id, np.asarray(center, float), ts,
                                  lk.anchor))  # fmt: skip

    def label(self, lk: Lock) -> dict[str, Any]:
        # `confirmed`: shu paytda boshqa kamera shu umumiy trekda xodimni yuz bilan tasdiqlagan
        # (yuz bosqichi shu trekdagi yuzni xodim galereyasiga saqlashi mumkin)
        faced = self.faced.get(lk.gid) if lk.gid is not None else None
        confirmed = lk.how != "yuz" and faced is not None and faced[0] == lk.person_id
        return {"person_id": lk.person_id, "name": lk.name, "role": lk.role, "method": METHOD,
                "conf": lk.conf, "via": lk.how, "confirmed": confirmed}  # fmt: skip
