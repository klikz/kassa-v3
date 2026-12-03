"""`vision` ichidagi sessiya bosqichi: umumiy treklar -> sessiyalar (bazaga yoziladi).

- Eshiklar faol chizmadan (60 s da bir yangilanadi); eshik yoki kalibrovka bo'lmasa sessiya
  hisoblanmaydi.
- Sessiyaning kiyim profili uning treklari namunalaridan yig'iladi (faqat ishonchli
  bog'lanishlarda: kuzatuv, yuz, kiyim); egasiz sessiyaga yangi trekni biriktirishda ishlatiladi.
  Profil trek bo'yicha saqlanadi: sessiyadan ajratilgan trekning (boshqa odam) namunalari
  sessiya profilidan chiqariladi.
- Tashrif bazaga faqat `activate` chaqirilganda (tasdiqlangan hodisa) sessiya bo'lib yoziladi.
- Xodim (yuzidan tanilgan) sessiyaga kirmaydi; stol ortidagi (kassir joyidagi) trek mijoz
  sessiyasiga joy yoki kiyim bo'yicha qo'shilmaydi (faqat yuz bilan).
- Kassa oldidagi (stolning mijoz tomonidagi) trekka kassa raqami beriladi: chiqib ketgan
  sessiya navbatdagi odam kelganda darhol yopiladi (`SessionManager._next_at_desk`).
- Trekka `session` = {sid, id, method, conf} yoziladi (`id` sessiya yaratilguncha None);
  sessiya shaxsi aniqlangan bo'lsa, ishonchli bog'langan (kuzatuv, yuz, kiyim) yuzi ko'rinmagan
  trekka o'sha shaxs `SESSIYA` usuli bilan beriladi. Joy bo'yicha yoki noaniq bog'langan trekka
  ism berilmaydi (hodisa boshqa odamga yozilib ketmasin).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable
from typing import Any

from loguru import logger

from app.logic.appearance import CASH_ROLES, AppearanceSettings, Profile
from app.logic.floorplan import desk_side
from app.logic.sessions import (
    JOY,
    KIYIM,
    KUZATUV,
    YUZ,
    Session,
    SessionManager,
    SessionSettings,
    TrackState,
    doors_from_plan,
)

RELIABLE = {KUZATUV, YUZ, KIYIM}


class SessionStage:
    def __init__(
        self,
        floor: Any,  # FloorStage
        session_factory: Callable[[], Any] | None = None,
        appearance: Any | None = None,  # AppearanceStage
        manager: SessionManager | None = None,
    ) -> None:
        self.floor = floor
        self.Session = session_factory
        self.appearance = appearance
        self.manager = manager
        self.resolver: Callable[[int | None], int | None] | None = None
        self.profiles: dict[int, dict[int, Profile]] = {}  # sid -> gid -> kiyim profili
        self.store = None
        self.loaded = -1e9 if manager is None else float("inf")
        self.names: dict[int, tuple[str, str]] = {}
        self.stats = {"opened": 0, "closed": 0, "links": 0}
        # `activate` stol hodisalarining fon oqimidan chaqiriladi
        self.lock = threading.RLock()

    # --- sozlash ------------------------------------------------------------------

    def reload(self, now: float) -> None:
        if self.Session is None or now - self.loaded < 60:
            return
        self.loaded = now
        self.names.clear()  # panelda ism o'zgargan bo'lishi mumkin
        from sqlalchemy import select

        from app.logic.floorplan import FloorplanData
        from app.logic.sessions import SETTINGS_KEY
        from app.storage.models import Floorplan
        from app.storage.sessions import SessionStore, close_dangling
        from app.storage.settings import get_setting

        try:
            with self.Session() as db:
                fp = db.scalar(select(Floorplan).where(Floorplan.is_active.is_(True)))
                fp_id, fp_data = (fp.id, fp.data) if fp else (None, None)
                cfg = get_setting(db, SETTINGS_KEY, SessionSettings)
                if self.store is None:
                    n = close_dangling(db)
                    db.commit()
                    if n:
                        logger.info("Oldingi ishga tushirishdan qolgan {} ta sessiya yopildi", n)
        except Exception as e:  # noqa: BLE001
            logger.warning("sessiya sozlamalari o'qilmadi: {}", e)
            return
        doors = doors_from_plan(FloorplanData.model_validate(fp_data)) if fp_data else []
        if self.manager is None:
            self.manager = SessionManager(doors, cfg, self._app_sim)
        else:
            self.manager.doors, self.manager.cfg = doors, cfg
        if self.store is None:
            ext = getattr(self.appearance, "extractor", None)
            name = getattr(ext, "space_name", None) or getattr(
                getattr(ext, "model", None), "name", ""
            )
            self.store = SessionStore(fp_id, name)
        elif fp_id:
            self.store.floorplan_id = fp_id
        self.store.pre_event_s = cfg.pre_event_s
        if self.resolver is not None:
            self.store.resolver = self.resolver
        if not doors:
            logger.warning("Chizmada eshik yo'q: sessiyalar hisoblanmaydi")

    # --- sessiyani yaratish ---------------------------------------------------------

    def activate(self, sids: Iterable[int], at: float) -> dict[int, int]:
        """`at` vaqtidagi tasdiqlangan hodisa: shu tashriflar uchun sessiya yaratiladi.
        Qaytaradi: {sid: sessions.id} (topilmagan tashriflar kirmaydi)."""
        out: dict[int, int] = {}
        with self.lock:
            if self.Session is None or self.store is None:
                return out
            try:
                with self.Session() as db:
                    for sid in dict.fromkeys(sids):
                        pk = self.store.activate(db, sid, at)
                        if pk is not None:
                            out[sid] = pk
                    db.commit()
            except Exception as e:  # noqa: BLE001 - hodisa sessiyasiz ham saqlanadi
                logger.exception("sessiya yaratilmadi: {}", e)
                return {}
        return out

    # --- kiyim ----------------------------------------------------------------------

    def _gid_profiles(self, gid: int) -> list[tuple[Profile, str]]:
        if self.appearance is None:
            return []
        g = self.floor.fusion.tracks.get(gid)
        if g is None:
            return []
        out = []
        for cam, lid in g.cameras.items():
            p = self.appearance.profile(cam, lid)
            if p is not None and len(p):
                out.append((p, self.appearance.role(cam)))
        return out

    def _app_sim(self, t: TrackState, s: Session) -> float | None:
        cfg: AppearanceSettings = self.appearance.cfg
        best = None
        for sp in self.profiles.get(s.sid, {}).values():
            if not len(sp):
                continue
            for p, role in self._gid_profiles(t.gid):
                upper = role in CASH_ROLES or bool(sp.roles & CASH_ROLES)
                sc = p.similarity(sp, upper, cfg)
                if sc is not None and (best is None or sc.total > best):
                    best = sc.total
        return best

    def _grow_profiles(self) -> None:
        if self.appearance is None or self.manager is None:
            return
        cfg = self.appearance.cfg
        for s in self.manager.open_sessions():
            for gid in s.gids:
                lk = s.link_of(gid)
                if lk is None or lk.methods[0] not in RELIABLE:
                    continue
                prof = self.profiles.setdefault(s.sid, {}).setdefault(gid, Profile())
                for p, role in self._gid_profiles(gid):
                    for obs in p.samples[-3:]:
                        prof.add(obs, cfg, role)

    # --- har sikl -------------------------------------------------------------------

    def process(self, items: list[tuple[str, Any, list, Any]], ts: float) -> None:
        with self.lock:
            self._process(items, ts)

    def _process(self, items: list[tuple[str, Any, list, Any]], ts: float) -> None:
        self.reload(time.monotonic())
        m = self.manager
        if m is None or not m.doors or not self.floor.cameras:
            return
        fusion = self.floor.fusion
        states = [
            TrackState(
                g.gid,
                g.xy.copy(),
                g.person_id,
                0.0,
                None,
                g.data.pop("revoked", None),
                g.data.get("waiting", False),
                self._name(g.person_id)[1] if g.person_id is not None else None,
                self._behind_desk(g.xy),
                self._desk_front(g.xy, m.cfg.desk_front_m),
            )  # fmt: skip
            for g in fusion.tracks.values()
            if g.last_ts == fusion.ts
        ]
        events = m.update(states, [g.gid for g in fusion.ended], ts)
        self._grow_profiles()
        if events:
            self._persist(events)
            for e in events:
                if e.kind == "open":
                    self.stats["opened"] += 1
                elif e.kind == "close":
                    self.stats["closed"] += 1
                    self.profiles.pop(e.sid, None)
                elif e.kind == "link":
                    self.stats["links"] += 1
                elif e.kind == "unlink" and e.gid is not None:
                    self.profiles.get(e.sid, {}).pop(e.gid, None)  # boshqa odamning kiyimi
                elif e.kind == "merge" and (drop := e.data.get("merged")) is not None:
                    self.profiles.setdefault(e.sid, {}).update(self.profiles.pop(drop, {}))
        self._label(items)

    def _behind_desk(self, xy) -> bool:
        """Kassa stolining kassir tomonida, stol chetidan nari (`floorplan.desk_side`)."""
        d = desk_side(xy, getattr(self.floor, "desks", None) or [])
        return bool(d and d["side"] == "cashier" and d["edge_m"] >= 0)

    def _desk_front(self, xy, max_m: float):
        """Kassa oldida (stolning mijoz tomonida, chetidan `max_m` gacha): kassa raqami."""
        d = desk_side(xy, getattr(self.floor, "desks", None) or [])
        if not d or d["side"] != "customer" or d["edge_m"] > max_m:
            return None
        return d["till"] if d["till"] is not None else -1

    def _persist(self, events) -> None:
        if self.Session is None or self.store is None:
            return
        cams = {}
        samples = {}
        for e in events:
            if e.gid is None:
                continue
            g = self.floor.fusion.tracks.get(e.gid)
            cams[e.gid] = dict(g.cameras) if g else {}
            if e.kind == "link":
                samples[e.gid] = [o for p, _r in self._gid_profiles(e.gid) for o in p.samples]
        try:
            with self.Session() as db:
                self.store.apply(db, events, cams, samples)
                db.commit()
        except Exception as e:  # noqa: BLE001 - tahlil to'xtamasin
            logger.exception("sessiya yozilmadi: {}", e)

    def _label(self, items) -> None:
        m = self.manager
        for cam, _frame, tracks, _k in items:
            for t in tracks:
                if (t.data.get("person") or {}).get("method") == "SESSIYA":
                    del t.data["person"]
                gid = self.floor.fusion.gid_of(cam, t.id)
                sid = m.by_gid.get(gid) if gid is not None else None
                if sid is None:
                    # eskirgan sessiya qolmasin (trek boshqa odamga o'tgan yoki sessiya yopilgan)
                    t.data.pop("session", None)
                    continue
                s = m.sessions[sid]
                lk = s.link_of(gid)
                method = lk.methods[0] if lk else JOY
                db_id = self.store.db_ids.get(sid) if self.store else None
                t.data["session"] = {"sid": sid, "id": db_id, "method": method,
                                     "conf": lk.confidence if lk else 0.0,
                                     "ambiguous": s.ambiguous}  # fmt: skip
                p = t.data.get("person")
                if s.person_id is not None and method in RELIABLE and (
                        p is None or p.get("method") not in ("YUZ", "TANA")):  # fmt: skip
                    name, role = self._name(s.person_id)
                    t.data["person"] = {
                        "person_id": s.person_id, "name": name, "role": role,
                        "method": "SESSIYA", "conf": lk.confidence if lk else 0.0,
                    }  # fmt: skip

    def _name(self, pid: int) -> tuple[str, str]:
        if pid <= 0:  # vaqtinchalik mehmon (`app/vision/guests.py`): hali bazada yo'q
            from app.storage.models import PersonRole

            return f"#{pid}", PersonRole.guest.value
        if pid not in self.names and self.Session is not None:
            from app.storage.models import Person

            with self.Session() as db:
                p = db.get(Person, pid)
                self.names[pid] = (p.name, p.role.value) if p else (f"#{pid}", "")
        return self.names.get(pid, (f"#{pid}", ""))

    def shutdown(self, ts: float) -> None:
        if self.manager is not None:
            with self.lock:
                ev = self.manager.close_all(ts, "manual")
                if ev:
                    self._persist(ev)
