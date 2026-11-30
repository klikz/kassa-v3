"""`vision` ichidagi sessiya bosqichi: umumiy treklar -> sessiyalar (bazaga yoziladi).

- Eshiklar faol chizmadan (60 s da bir yangilanadi); eshik yoki kalibrovka bo'lmasa sessiya
  hisoblanmaydi.
- Sessiyaning kiyim profili uning treklari namunalaridan yig'iladi (faqat ishonchli
  bog'lanishlarda: kuzatuv, yuz, kiyim); egasiz sessiyaga yangi trekni biriktirishda ishlatiladi.
- Trekka `session` = {id, method, conf} yoziladi; sessiya yuz bo'yicha tanilgan bo'lsa, yuzi
  ko'rinmagan trekka ham o'sha shaxs sessiya usuli bilan beriladi (masalan `KIYIM 87%`).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from loguru import logger

from app.logic.appearance import CASH_ROLES, AppearanceSettings, Profile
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
        self.profiles: dict[int, Profile] = {}  # sid -> kiyim profili
        self.store = None
        self.loaded = -1e9 if manager is None else float("inf")
        self.names: dict[int, tuple[str, str]] = {}
        self.stats = {"opened": 0, "closed": 0, "links": 0}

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
        if self.store is None or (fp_id and self.store.floorplan_id != fp_id):
            ext = getattr(self.appearance, "extractor", None)
            name = getattr(ext, "space_name", None) or getattr(
                getattr(ext, "model", None), "name", ""
            )
            store = SessionStore(fp_id, name)
            if self.store is not None:
                store.db_ids, store.link_ids = self.store.db_ids, self.store.link_ids
            self.store = store
        if not doors:
            logger.warning("Chizmada eshik yo'q: sessiyalar hisoblanmaydi")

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
        sp = self.profiles.get(s.sid)
        if sp is None or not len(sp):
            return None
        cfg: AppearanceSettings = self.appearance.cfg
        best = None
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
                prof = self.profiles.setdefault(s.sid, Profile())
                for p, role in self._gid_profiles(gid):
                    for obs in p.samples[-3:]:
                        prof.add(obs, cfg, role)

    # --- har sikl -------------------------------------------------------------------

    def process(self, items: list[tuple[str, Any, list, Any]], ts: float) -> None:
        self.reload(time.monotonic())
        m = self.manager
        if m is None or not m.doors or not self.floor.cameras:
            return
        fusion = self.floor.fusion
        states = [
            TrackState(g.gid, g.xy.copy(), g.person_id, 0.0, None)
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
        self._label(items)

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
                gid = self.floor.fusion.gid_of(cam, t.id)
                sid = m.by_gid.get(gid) if gid is not None else None
                if sid is None:
                    continue
                s = m.sessions[sid]
                lk = s.link_of(gid)
                method = lk.methods[0] if lk else JOY
                db_id = self.store.db_ids.get(sid) if self.store else None
                t.data["session"] = {"id": db_id or sid, "method": method,
                                     "conf": lk.confidence if lk else 0.0,
                                     "ambiguous": s.ambiguous}  # fmt: skip
                p = t.data.get("person")
                if s.person_id is not None and (p is None or p.get("method") != "YUZ"):
                    name, role = self._name(s.person_id)
                    t.data["person"] = {
                        "person_id": s.person_id, "name": name, "role": role,
                        "method": method, "conf": lk.confidence if lk else 0.0,
                    }  # fmt: skip

    def _name(self, pid: int) -> tuple[str, str]:
        if pid not in self.names and self.Session is not None:
            from app.storage.models import Person

            with self.Session() as db:
                p = db.get(Person, pid)
                self.names[pid] = (p.name, p.role.value) if p else (f"#{pid}", "")
        return self.names.get(pid, (f"#{pid}", ""))

    def shutdown(self, ts: float) -> None:
        if self.manager is not None:
            ev = self.manager.close_all(ts, "manual")
            if ev:
                self._persist(ev)
