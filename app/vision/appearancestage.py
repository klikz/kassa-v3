"""`vision` ichidagi kiyim bosqichi: treklardan namuna, trek profili va kameralararo moslik.

- Har trekdan 0.5 s da bir namuna (to'silgan yoki kichik bo'lsa profilga qo'shilmaydi: bir trek
  ichidagi bog'lanish ishonchli, lekin boshqa odam bilan qoplanganda namuna aralashadi).
- Trek profili boshqa kameralardagi faol va yaqinda tugagan treklar bilan solishtiriladi
  (kassa kamerasi ishtirok etsa faqat ustki kiyim). Shu kameradagi bir vaqtda faol treklar
  nomzod emas (ular boshqa odamlar).
- Moslik qabul qilinsa va nomzod hozir ko'rinib turgan, yuz bo'yicha tasdiqlangan trek bo'lsa,
  trekka o'sha shaxs `KIYIM` usuli bilan beriladi (tugagan trekdan ism o'tmaydi: chiqib ketgan
  odam o'rnida kelgan, kiyimi o'xshash odam uning ismini olardi). Belgi har siklda qayta
  qo'yiladi: manba bekor bo'lsa, moslik yo'qolsa yoki shaxs shu kamerada yuz bo'yicha boshqa
  trekda bo'lsa o'chadi. Yuz har doim ustun.
  Sessiyalarga bog'lash T2.5 da shu moslikdan foydalanadi.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from loguru import logger

from app.logic.appearance import AppearanceSettings, Profile, rank, upper_only_for
from app.vision.reid import AppearanceExtractor

METHOD = "KIYIM"


def infer_role(camera_id: str) -> str:
    for r in ("customer", "cashier"):
        if r in camera_id:
            return r
    return "general"


@dataclass
class AppearanceStageConfig:
    interval_s: float = 0.5
    max_per_cycle: int = 12
    link_interval_s: float = 1.0


@dataclass
class TrackApp:
    camera_id: str
    track_id: int
    started: float
    profile: Profile = field(default_factory=Profile)
    last_try: float = -1e9
    last_link: float = -1e9
    ended_at: float | None = None
    person: dict[str, Any] | None = None  # yuz bo'yicha tanilgan bo'lsa
    waiting: bool = False  # kutish joyida
    link: dict[str, Any] | None = None
    colors: dict[str, str] = field(default_factory=dict)


class AppearanceStage:
    def __init__(
        self,
        extractor: AppearanceExtractor,
        roles: dict[str, str] | None = None,
        cfg: AppearanceSettings | None = None,
        stage_cfg: AppearanceStageConfig | None = None,
        redis: Any | None = None,
        session_factory: Any | None = None,
    ) -> None:
        self.extractor = extractor
        self.Session = session_factory
        self.settings_loaded = -1e9
        self.redis = redis
        self.center_key = f"kassa3:reid_center:{getattr(extractor.model, 'name', 'reid')}"
        self.center_saved = 0.0
        self._load_center()
        self.roles = roles or {}
        self.cfg = cfg or AppearanceSettings()
        self.scfg = stage_cfg or AppearanceStageConfig()
        self.tracks: dict[tuple[str, int], TrackApp] = {}
        self.stats = {"samples": 0, "added": 0, "links": 0, "labels": 0}

    def _load_center(self) -> None:
        if self.redis is None:
            return
        try:
            raw = self.redis.get(self.center_key)
            if raw:
                st = json.loads(raw)
                self.extractor.center_full.load(st["full"])
                self.extractor.center_upper.load(st["upper"])
        except Exception as e:  # noqa: BLE001
            logger.warning("re-ID o'rtachasi o'qilmadi: {}", e)

    def _save_center(self, now: float) -> None:
        if self.redis is None or now - self.center_saved < 60:
            return
        self.center_saved = now
        st = {"full": self.extractor.center_full.state(),
              "upper": self.extractor.center_upper.state()}  # fmt: skip
        try:
            self.redis.set(self.center_key, json.dumps(st))
        except Exception as e:  # noqa: BLE001
            logger.warning("re-ID o'rtachasi saqlanmadi: {}", e)

    def reload_settings(self, now: float) -> None:
        """Panelda o'zgargan chegaralar 30 s ichida kuchga kiradi."""
        if self.Session is None or now - self.settings_loaded < 30:
            return
        self.settings_loaded = now
        from app.logic.appearance import SETTINGS_KEY
        from app.storage.settings import get_setting

        try:
            with self.Session() as db:
                self.cfg = get_setting(db, SETTINGS_KEY, AppearanceSettings)
        except Exception as e:  # noqa: BLE001
            logger.warning("kiyim sozlamalari o'qilmadi: {}", e)

    def role(self, camera_id: str) -> str:
        return self.roles.get(camera_id) or infer_role(camera_id)

    # --- har sikl -----------------------------------------------------------------

    def process(self, items: list[tuple[str, np.ndarray, list, Any, np.ndarray]], ts: float):
        """items: (kamera, kadr, faol treklar, nuqtalar (N,17,3) | None, detektsiyalar (N,5))."""
        self.reload_settings(time.monotonic())
        want: list[tuple[TrackApp, Any, np.ndarray, Any, np.ndarray]] = []
        for cam, frame, tracks, kps, dets in items:
            for t in tracks:
                ta = self.tracks.get((cam, t.id))
                if ta is None:
                    ta = self.tracks[(cam, t.id)] = TrackApp(cam, t.id, t.first_ts)
                p = t.data.get("person")
                if p and p.get("method") == METHOD:
                    del t.data["person"]
                    p = None
                # manba faqat hozir yuz bilan tasdiqlangan trek; tugagan trekda oxirgisi qoladi
                fresh = p and p.get("method") == "YUZ" and p.get("fresh", True)
                ta.person = p if fresh else None
                ta.waiting = bool(t.data.get("waiting"))
                if t.det_index < 0 or ts - ta.last_try < self.scfg.interval_s:
                    continue
                k = kps[t.det_index] if kps is not None and t.det_index < len(kps) else None
                others = np.delete(dets[:, :4], t.det_index, axis=0) if len(dets) else dets
                want.append((ta, t, frame, k, others))
        # namunasi kam treklar birinchi
        want.sort(key=lambda w: len(w[0].profile))
        want = want[: self.scfg.max_per_cycle]
        if want:
            obs = self.extractor([(fr, t.box, k, o) for _ta, t, fr, k, o in want])
            for (ta, _t, _fr, _k, _o), ob in zip(want, obs, strict=True):
                ta.last_try = ts
                if ob is None:
                    continue
                self.stats["samples"] += 1
                ob.camera_id, ob.ts = ta.camera_id, ts
                if ob.quality >= self.cfg.min_quality and ta.profile.add(
                    ob, self.cfg, self.role(ta.camera_id)
                ):
                    self.stats["added"] += 1
                if ob.upper_hex:
                    ta.colors = {"upper": ob.upper_hex, "lower": ob.lower_hex}
            self._save_center(time.monotonic())
        for cam, _frame, tracks, _k, _d in items:
            # shu kamerada yuz bo'yicha band shaxslar
            busy = {p["person_id"]: t.id for t in tracks
                    if (p := t.data.get("person")) and p.get("method") == "YUZ"}  # fmt: skip
            for t in tracks:
                ta = self.tracks[(cam, t.id)]
                self._link(ta, ts, busy)
                self._label(ta, t, busy)
                if ta.colors:
                    t.data["app"] = {**ta.colors, "n": len(ta.profile)}

    def _link(self, ta: TrackApp, ts: float, busy: dict[int, int]) -> None:
        cfg = self.cfg
        if len(ta.profile) < cfg.samples_to_decide or ts - ta.last_link < self.scfg.link_interval_s:
            return
        ta.last_link = ts
        role = self.role(ta.camera_id)
        cands = {}
        for key, other in self.tracks.items():
            if other is ta or not len(other.profile):
                continue
            if other.camera_id == ta.camera_id and (
                other.ended_at is None or other.ended_at > ta.started
            ):
                continue  # bir vaqtda bir kamerada = boshqa odam
            pid = other.person["person_id"] if other.person else None
            if pid is not None and busy.get(pid, ta.track_id) != ta.track_id:
                continue  # bu shaxs shu kamerada boshqa trekda
            upper = upper_only_for(role, self.role(other.camera_id))
            cands[key] = (other.profile, upper)
        d = rank(ta.profile, cands, cfg) if cands else None
        if d is None or d.key is None or d.score < cfg.threshold:
            ta.link = None
            return

        def who(key) -> object:
            p = self.tracks[key].person
            return p["person_id"] if p else key

        # farq boshqa odamlarga nisbatan (bitta shaxsning bir nechta treki raqib emas)
        second = next((r.score.total for r in d.ranked[1:] if who(r.key) != who(d.key)), 0.0)
        if len(ta.profile) < cfg.samples_to_decide or d.score - second < cfg.margin:
            ta.link = None
            return
        other = self.tracks[d.key]  # type: ignore[index]
        if not ta.link or (ta.link["camera_id"], ta.link["track_id"]) != d.key:
            logger.info(
                "{} trek {} = {} trek {} (kiyim {:.2f}, keyingisi {:.2f})",
                ta.camera_id, ta.track_id, other.camera_id, other.track_id, d.score, second,
            )  # fmt: skip
        ta.link = {
            "camera_id": other.camera_id, "track_id": other.track_id,
            "score": round(d.score, 3), "second": round(second, 3),
        }  # fmt: skip
        self.stats["links"] += 1

    def _label(self, ta: TrackApp, t, busy: dict[int, int]) -> None:
        link = ta.link
        if not link:
            t.data.pop("app_link", None)
            return
        t.data["app_link"] = link
        other = self.tracks.get((link["camera_id"], link["track_id"]))
        cur = t.data.get("person")
        if other is None or not other.person or (cur is not None and cur.get("method") != "POL"):
            return
        if other.ended_at is not None:
            return  # tugagan trekning ismi kiyim bo'yicha yangi odamga o'tmaydi (s420)
        if busy.get(other.person["person_id"], ta.track_id) != ta.track_id:
            return
        if other.waiting != ta.waiting:  # kutayotgandan kassadagiga (va aksincha) ism o'tmaydi
            return
        t.data["person"] = {
            **other.person, "method": METHOD, "conf": link["score"],
            "via": f"{other.camera_id}:{other.track_id}",
        }  # fmt: skip
        self.stats["labels"] += 1

    def ended(self, camera_id: str, track_id: int, ts: float) -> None:
        ta = self.tracks.get((camera_id, track_id))
        if ta is not None:
            ta.ended_at = ts
        cut = ts - self.cfg.memory_s
        for k in [k for k, v in self.tracks.items() if v.ended_at is not None and v.ended_at < cut]:
            del self.tracks[k]

    def profile(self, camera_id: str, track_id: int) -> Profile | None:
        ta = self.tracks.get((camera_id, track_id))
        return ta.profile if ta else None
