"""`vision` ichidagi yuz bosqichi: treklardan yuz olish, tanish, yangi mehmon ochish.

Har trekdan yuz kadr sayin emas, oraliq bilan olinadi (aniqlanmagan trek 0.25 s, aniqlangani
1 s). Galereya `kassa:faces_version` o'zgarsa (panelda xodim qo'shilsa) yoki 30 s da bir qayta
yuklanadi.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
from loguru import logger
from sqlalchemy.orm import Session

from app.logic.faces import Decision, FaceIdentifier, FaceSettings, Gallery, Sample
from app.storage import faces as repo
from app.storage.models import Person
from app.vision.face import FaceEngine, FaceObs

METHOD = "YUZ"


@dataclass
class FaceStageConfig:
    interval_unknown_s: float = 0.25
    interval_known_s: float = 1.0
    max_per_cycle: int = 4
    reload_s: float = 30.0


class FaceStage:
    def __init__(
        self,
        engine: FaceEngine,
        session_factory: Callable[[], Session] | None,
        redis: Any | None = None,
        cfg: FaceStageConfig | None = None,
    ) -> None:
        self.engine = engine
        self.Session = session_factory
        self.redis = redis
        self.cfg = cfg or FaceStageConfig()
        self.gallery = Gallery()
        self.identifier = FaceIdentifier(self.gallery, FaceSettings())
        self.last_try: dict[tuple[str, int], float] = {}
        self.version: str | None = None
        self.loaded_at = 0.0
        self.stats = {"faces": 0, "matches": 0, "new": 0, "added": 0}
        self.reload(force=True)

    # --- galereya ---------------------------------------------------------------

    def reload(self, force: bool = False) -> None:
        if self.Session is None:
            return
        now = time.monotonic()
        ver = None
        if self.redis is not None:
            try:
                v = self.redis.get(repo.VERSION_KEY)
                ver = v.decode() if isinstance(v, bytes) else v
            except Exception:  # noqa: BLE001
                ver = None
        if not force and ver == self.version and now - self.loaded_at < self.cfg.reload_s:
            return
        with self.Session() as db:
            repo.load_gallery(db, self.gallery)
            self.identifier.cfg = repo.load_face_settings(db)
        self.version, self.loaded_at = ver, now
        logger.debug("Yuz galereyasi: {} vektor", len(self.gallery))

    # --- har sikl -----------------------------------------------------------------

    def process(self, camera_id: str, frame: np.ndarray, tracks: list, kps, ts: float) -> None:
        self.reload()
        now = time.monotonic()
        budget = self.cfg.max_per_cycle
        # avval hali aniqlanmaganlar
        order = sorted(tracks, key=lambda t: self.label(camera_id, t.id) is not None)
        for t in order:
            if budget <= 0:
                break
            if t.det_index < 0:
                continue
            key = (camera_id, t.id)
            known = self.label(camera_id, t.id) is not None
            gap = self.cfg.interval_known_s if known else self.cfg.interval_unknown_s
            if now - self.last_try.get(key, 0.0) < gap:
                continue
            self.last_try[key] = now
            budget -= 1
            k = kps[t.det_index] if kps is not None and t.det_index < len(kps) else None
            obs = self.engine.from_track(frame, t.box, k)
            if obs is None:
                continue
            self.stats["faces"] += 1
            t.data["face_q"] = round(obs.quality, 2)
            for d in self.identifier.observe(key, Sample(obs.vector, obs.quality, obs.pose, ts,
                                                         (obs, camera_id))):  # fmt: skip
                self._apply(key, d, ts)
            lbl = self.label(camera_id, t.id)
            if lbl:
                t.data["person"] = lbl

    def forget(self, camera_id: str, track_id: int) -> None:
        self.identifier.forget((camera_id, track_id))
        self.last_try.pop((camera_id, track_id), None)

    def label(self, camera_id: str, track_id: int) -> dict[str, Any] | None:
        st = self.identifier.state((camera_id, track_id))
        if st is None or st.person_id is None:
            return None
        pid = st.person_id
        return {
            "person_id": pid,
            "name": self.gallery.names.get(pid, f"#{pid}"),
            "role": self.gallery.roles.get(pid, ""),
            "method": METHOD,
            "conf": round(st.similarity, 3),
        }

    # --- qarorlarni bajarish ------------------------------------------------------

    def _apply(self, key: tuple[str, int], d: Decision, ts: float) -> None:
        if self.Session is None:
            return
        when = datetime.fromtimestamp(ts, UTC)
        with self.Session() as db:
            if d.kind == "match":
                self.stats["matches"] += 1
                p = db.get(Person, d.person_id)
                if p:
                    p.last_seen_at = when
                logger.info("{} trek {}: {} (yuz {:.2f})", key[0], key[1],
                            self.gallery.names.get(d.person_id), d.similarity)  # fmt: skip
            elif d.kind == "new":
                p = repo.create_guest(db, when)
                for s in d.samples:
                    obs, cam = s.payload  # type: ignore[misc]
                    self._store(db, p.id, obs, cam)
                self.gallery.names[p.id] = p.name
                self.gallery.roles[p.id] = p.role.value
                self.identifier.assign(key, p.id, 1.0)
                self.stats["new"] += 1
                logger.info("{} trek {}: yangi shaxs {}", key[0], key[1], p.name)
            elif d.kind == "add_sample" and d.person_id is not None:
                obs, cam = d.samples[0].payload  # type: ignore[misc]
                self._store(db, d.person_id, obs, cam)
                removed = repo.prune_auto_faces(
                    db, d.person_id, self.identifier.cfg.max_auto_vectors
                )
                if removed:
                    keep = ~np.isin(self.gallery.face_ids, removed)
                    self.gallery.vectors = self.gallery.vectors[keep]
                    self.gallery.person_ids = self.gallery.person_ids[keep]
                    self.gallery.face_ids = self.gallery.face_ids[keep]
                self.stats["added"] += 1
            db.commit()

    def _store(self, db: Session, person_id: int, obs: FaceObs, camera_id: str) -> None:
        f = repo.add_face(
            db, person_id, obs.vector, quality=obs.quality, pose=obs.pose, image=obs.aligned,
            camera_id=camera_id, source="auto",
        )  # fmt: skip
        self.gallery.add(f.id, person_id, obs.vector)
