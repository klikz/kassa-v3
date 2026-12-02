"""`vision` ichidagi yuz bosqichi: treklardan yuz olish, tanish, yangi mehmon ochish.

Har trekdan yuz kadr sayin emas, oraliq bilan olinadi (aniqlanmagan trek 0.25 s, aniqlangani
1 s). Galereya `kassa3:faces_version` o'zgarsa (panelda shaxs qo'shilsa yoki o'chirilsa) yoki 30 s
da bir qayta yuklanadi. Qaror qoidalari `app/logic/faces.py` da.

Trekka har siklda `person` (usul `YUZ`) qayta yoziladi: bekor qilingan ism trekda qolib
ketmaydi; bekor qilingan siklda `face_revoked` belgisi qo'yiladi (pol xaritasi va sessiyalar
o'sha shaxsni shu trekdan olib tashlaydi). Trekning yuz holati boshqa trekka o'tmaydi.

Yangi yuz bazaga darhol yozilmaydi: vaqtinchalik manfiy raqam bilan xotirada saqlanadi
(`app/vision/guests.py`) va faqat hodisasi bo'lsa (`materialize`) shaxs bo'ladi. Yozilgandan keyin
ham shu jarayon ichida vaqtinchalik raqami bilan yuradi (tashrif va umumiy treklar uzilmasin).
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

from app.logic import identity
from app.logic.faces import (
    Decision,
    FaceIdentifier,
    FaceSettings,
    Gallery,
    Sample,
    TrackFaces,
    grade,
)
from app.storage import faces as repo
from app.storage.models import Person
from app.vision.face import PROFILE_POSE, FaceEngine, FaceObs
from app.vision.face2 import combine
from app.vision.guests import ANSWER, ANSWER_TTL_S, MAX_VECTORS, REQUESTS, Guests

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
        self.revoked: dict[tuple[str, int], int] = {}  # shu siklda bekor qilingan qarorlar
        self.version: str | None = None
        self.loaded_at = 0.0
        self.ensemble = False  # ikkala model birga ishlayaptimi
        self.guests = Guests()
        self.next_face_id = -1  # xotiradagi (bazasiz) vektorlar raqami
        # faces: solishtirilgan kadrlar (profile: ulardan yon yuz); no_face: kesmada yuz yo'q;
        # rejected: model normasi past (ensa, xira); low_quality: kichik yoki noaniq yuz
        self.stats = dict.fromkeys(("faces", "profile", "matches", "new", "added", "revoked",
                                    "rejected", "no_face", "low_quality"), 0)  # fmt: skip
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
            cfg = repo.load_face_settings(db)
            second = getattr(self.engine, "second", None)
            ensemble = cfg.ensemble and second is not None
            if ensemble and (n := repo.backfill_vector2(db, second)):
                db.commit()
                logger.info("{} ta yuzga ikkinchi vektor hisoblandi", n)
            if ensemble != self.ensemble:  # vektor o'lchami o'zgaradi: qarorlar qaytadan
                self.identifier.tracks.clear()
                self.ensemble = ensemble
                logger.info("Yuz tanish: {}", "SFace + AuraFace" if ensemble else "SFace")
            repo.load_gallery(db, self.gallery, ensemble)
            self._restore_guests()
            self.identifier.cfg = cfg.for_mode(ensemble)
        # panelda o'chirilgan yoki boshqasiga qo'shilgan shaxs treklarda qolmasin
        for key, tf in list(self.identifier.tracks.items()):
            if tf.person_id is not None and tf.person_id not in self.gallery.names:
                self.identifier.forget(key)
        self.version, self.loaded_at = ver, now
        logger.debug("Yuz galereyasi: {} vektor", len(self.gallery))

    # --- vaqtinchalik mehmonlar -------------------------------------------------------

    def _restore_guests(self) -> None:
        """Galereya bazadan qayta yuklandi: xotiradagi mehmonlar ustiga qo'shiladi; bazaga
        yozilganlari shu jarayonda vaqtinchalik raqami bilan qoladi."""
        g = self.gallery
        for guest in list(self.guests.pending.values()):
            tid, pid = guest.temp_id, guest.person_id
            if pid is None:
                g.names[tid], g.roles[tid] = "Mehmon (yangi)", "mehmon"
                for fid, (obs, _cam, _v) in zip(guest.face_ids, guest.samples, strict=True):
                    g.add(fid, tid, self._vector(obs))
                continue
            if pid not in g.names:  # o'chirilgan yoki boshqa shaxsga qo'shilgan
                self.guests.drop(tid)
                continue
            g.names[tid], g.roles[tid] = g.names.pop(pid), g.roles.pop(pid)
            if pid in g.thresholds:
                g.thresholds[tid] = g.thresholds.pop(pid)
            g.person_ids[g.person_ids == pid] = tid

    def _guest_sample(self, guest, obs: FaceObs, camera_id: str) -> None:
        if len(guest.samples) >= MAX_VECTORS:
            return
        fid = self.next_face_id
        self.next_face_id -= 1
        vec = self._vector(obs)
        guest.samples.append((obs, camera_id, vec))
        guest.face_ids.append(fid)
        self.gallery.add(fid, guest.temp_id, vec)

    def real_id(self, person_id: int | None) -> int | None:
        """Bazadagi shaxs raqami; hali yozilmagan mehmonda None."""
        if person_id is None or person_id > 0:
            return person_id
        guest = self.guests.get(person_id)
        return guest.person_id if guest is not None else None

    def materialize(self, temp_id: int | None, ts: float | None = None) -> int | None:
        """Vaqtinchalik mehmonni bazaga yozadi (yoki borini qaytaradi)."""
        if temp_id is None or temp_id > 0:
            return temp_id
        guest = self.guests.get(temp_id)
        if guest is None or self.Session is None:
            return None
        if guest.person_id is not None:
            return guest.person_id
        when = datetime.fromtimestamp(guest.last_ts if ts is None else ts, UTC)
        with self.Session() as db:
            p = repo.create_guest(db, when)
            for obs, cam, _vec in guest.samples:
                repo.add_face(db, p.id, obs.vector, quality=obs.quality, pose=obs.pose,
                              image=obs.aligned, camera_id=cam, source="auto",
                              vector2=obs.vector2)  # fmt: skip
            db.commit()
            guest.person_id = p.id
            self.gallery.names[temp_id] = p.name
        self.stats["new"] += 1
        logger.info("Yangi mehmon bazaga yozildi: {} ({})", self.gallery.names[temp_id], temp_id)
        return guest.person_id

    def _serve_guests(self) -> None:
        """`desk` so'ragan shaxslar (hodisasi bo'lgan mehmonlar)."""
        if self.redis is None:
            return
        try:
            for _ in range(20):
                raw = self.redis.lpop(REQUESTS)
                if raw is None:
                    return
                tid = int(raw)
                pid = self.materialize(tid)
                self.redis.set(f"{ANSWER}{tid}", pid or 0, ex=ANSWER_TTL_S)
        except Exception as e:  # noqa: BLE001 - Redis uzilsa tahlil to'xtamasin
            logger.warning("mehmon so'rovi bajarilmadi: {}", e)

    def _expire_guests(self, ts: float) -> None:
        held = {tf.person_id for tf in self.identifier.tracks.values()}
        for guest in self.guests.expired(ts, held):
            self.gallery.remove(guest.face_ids)
            self.guests.drop(guest.temp_id)
            for d in (self.gallery.names, self.gallery.roles):
                d.pop(guest.temp_id, None)
            self.loaded_at = 0.0  # bazaga yozilgani haqiqiy raqami bilan qayta yuklansin

    # --- har sikl -----------------------------------------------------------------

    def process(self, camera_id: str, frame: np.ndarray, tracks: list, kps, ts: float) -> None:
        self._serve_guests()
        self._expire_guests(ts)
        self.reload()
        now = time.monotonic()
        budget = self.cfg.max_per_cycle
        keys = {(camera_id, t.id) for t in tracks}
        # avval hali aniqlanmaganlar
        for t in sorted(tracks, key=lambda t: self._person_of(camera_id, t.id) is not None):
            if budget <= 0:
                break
            if t.det_index < 0:
                continue
            key = (camera_id, t.id)
            known = self._person_of(camera_id, t.id) is not None
            gap = self.cfg.interval_known_s if known else self.cfg.interval_unknown_s
            if now - self.last_try.get(key, -1e18) < gap:
                continue
            self.last_try[key] = now
            budget -= 1
            k = kps[t.det_index] if kps is not None and t.det_index < len(kps) else None
            sample = self._sample(self.engine.from_track(frame, t.box, k), camera_id, t, ts)
            if sample is None:
                continue
            held = self.identifier.held(ts, keys)
            exclude = frozenset(pid for pid, other in held.items() if other != key)
            decisions = self.identifier.observe(key, sample, exclude)
            for d in decisions:
                self._apply(key, d, ts)
            if not decisions:
                self._staff_photo(key, t, sample, exclude, ts)
        self._label(camera_id, tracks, ts)

    def _sample(self, obs: FaceObs | None, camera_id: str, t, ts: float) -> Sample | None:
        """Yuz kuzatuvi -> baholanadigan namuna (yaroqsiz bo'lsa None)."""
        if obs is None:
            self.stats["no_face"] += 1
            return None
        cfg = self.identifier.cfg
        profile = obs.pose == PROFILE_POSE
        usable, sharp = grade(cfg, obs.norm, obs.sface_norm, obs.residual)
        if not usable or (profile and not cfg.profile):
            self.stats["rejected"] += 1
            return None
        quality = obs.profile_q if profile else obs.quality
        if quality < cfg.min_quality:
            self.stats["low_quality"] += 1
            return None
        self.stats["faces"] += 1
        self.stats["profile"] += int(profile)
        t.data["face_q"] = round(quality, 2)
        # kutish joyidagi va kichik yuzlar galereyaga kirmaydi
        big = obs.size_px >= cfg.gallery_min_px and not t.data.get("waiting")
        norm_ok = obs.norm is None or obs.norm >= cfg.gallery_norm
        return Sample(
            self._vector(obs), quality, obs.pose, ts, (obs, camera_id),
            gallery_ok=sharp and big and not profile and quality >= cfg.gallery_quality,
            profile=profile, add_ok=profile and big and norm_ok,
        )  # fmt: skip

    def _vector(self, obs: FaceObs) -> np.ndarray:
        if self.ensemble and obs.vector2 is not None:
            return combine(obs.vector, obs.vector2)
        return obs.vector

    def _label(self, camera_id: str, tracks: list, ts: float) -> None:
        for t in tracks:
            t.data.pop("face_revoked", None)
            if (old := self.revoked.pop((camera_id, t.id), None)) is not None:
                t.data["face_revoked"] = old
            p = t.data.get("person")
            if p and p.get("method") == METHOD:
                del t.data["person"]
            lbl = self.label(camera_id, t.id, ts)
            if lbl:
                t.data["person"] = lbl
        identity.resolve(tracks)

    def _person_of(self, camera_id: str, track_id: int) -> int | None:
        st = self.identifier.state((camera_id, track_id))
        return st.person_id if st is not None else None

    def forget(self, camera_id: str, track_id: int) -> None:
        key = (camera_id, track_id)
        self.identifier.forget(key)
        self.last_try.pop(key, None)
        self.revoked.pop(key, None)

    def label(self, camera_id: str, track_id: int, ts: float | None = None
              ) -> dict[str, Any] | None:  # fmt: skip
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
            "fresh": ts is None or ts - st.confirmed_ts <= self.identifier.cfg.fresh_s,
        }

    # --- qarorlarni bajarish ------------------------------------------------------

    def _apply(self, key: tuple[str, int], d: Decision, ts: float) -> None:
        name = self.gallery.names.get(d.person_id) if d.person_id is not None else None
        if d.kind == "revoke":
            self.revoked[key] = d.person_id  # type: ignore[assignment]
            self.stats["revoked"] += 1
            logger.info("{} trek {}: {} bekor qilindi (yuz {:.2f})", key[0], key[1], name,
                        d.similarity)  # fmt: skip
            return
        if (guest := self.guests.get(d.person_id or 0)) is not None:
            guest.last_ts = ts
        if d.kind == "match":
            self.stats["matches"] += 1
            logger.info("{} trek {}: {} (yuz {:.2f})", key[0], key[1], name, d.similarity)
        if self.Session is None:
            return
        when = datetime.fromtimestamp(ts, UTC)
        with self.Session() as db:
            if d.kind == "match":
                pid = self.real_id(d.person_id)
                p = db.get(Person, pid) if pid is not None else None
                if p:
                    p.last_seen_at = when
            elif d.kind == "new":
                guest = self.guests.open(ts)
                tid = guest.temp_id
                self.gallery.names[tid], self.gallery.roles[tid] = "Mehmon (yangi)", "mehmon"
                for s in d.samples:
                    self._guest_sample(guest, *s.payload)  # type: ignore[misc]
                own = [self.gallery.person_scores(s.vector).get(tid, 0.0) for s in d.samples]
                self.identifier.assign(key, tid, float(np.median(own)), ts)
                logger.info("{} trek {}: yangi yuz {} (eng yaqin boshqa shaxs {:.2f})",
                            key[0], key[1], tid, d.similarity)  # fmt: skip
            elif d.kind == "add_sample" and d.person_id is not None:
                obs, cam = d.samples[0].payload  # type: ignore[misc]
                pid = self.real_id(d.person_id)
                if pid is None:  # hali bazada yo'q
                    if (guest := self.guests.get(d.person_id)) is not None:
                        self._guest_sample(guest, obs, cam)
                        self.stats["added"] += 1
                    return
                self._store(db, pid, obs, cam, d.person_id)
                cap = self.identifier.cfg.max_auto_vectors
                if removed := repo.prune_auto_faces(db, pid, cap):
                    self.gallery.remove(removed)
                self.stats["added"] += 1
            db.commit()

    def _staff_photo(self, key: tuple[str, int], t, s: Sample, exclude: frozenset[int],
                     ts: float) -> None:  # fmt: skip
        """Boshqa kamera (umumiy / kassir) shu umumiy trekda xodimni yuz bilan tasdiqlagan va
        xodim kuzatuvi shu kamera trekini ham xodimga qulflagan bo'lsa (masalan mijoz kamerasi
        kassirni orqadan yoki yon tomondan ko'rganda), trekning o'z yuzi tanilmasa ham bu yuz
        xodimning galereyasiga rasm bilan saqlanadi: keyin shu kamera uni o'zi taniydi.
        Himoya: yuz boshqa tanish shaxsga aniq o'xshamasin va xodimning o'ziga mutlaqo begona
        bo'lmasin; takror, sifatsiz va tez-tez qo'shish yo'q."""
        cfg = self.identifier.cfg
        p = t.data.get("person")
        if (self.Session is None or not cfg.auto_add or not p or p.get("method") != "TANA"
                or not p.get("confirmed") or p.get("person_id") is None):  # fmt: skip
            return
        pid = int(p["person_id"])
        if pid not in self.gallery.names or pid in exclude:
            return
        if s.profile:
            if not (cfg.profile_add and s.add_ok):
                return
        elif not s.gallery_ok:
            return
        tf = self.identifier.tracks.get(key)
        if tf is not None and tf.person_id not in (None, pid):
            return
        if tf is not None and tf.added >= cfg.add_per_track:
            return
        if ts - self.identifier.last_add.get(pid, -1e18) < cfg.add_every_s:
            return
        f = self.identifier.score(s)
        if f.top not in (None, pid) and f.best >= self.identifier.need(f.top, s.profile):
            return  # boshqa tanish odamning yuzi
        if f.scores.get(pid, 0.0) < cfg.revoke_below - 0.06 and self.gallery.count(pid) >= 3:
            return  # xodimga umuman o'xshamaydi: qulf xato bo'lishi mumkin
        if self.gallery.similar_to_person(s.vector, pid) >= cfg.add_max_similar:
            return  # takror
        real = self.real_id(pid)
        if real is None:
            return
        with self.Session() as db:
            self._store(db, real, s.payload[0], key[0], pid)  # type: ignore[index]
            if removed := repo.prune_auto_faces(db, real, cfg.max_auto_vectors):
                self.gallery.remove(removed)
            db.commit()
        self.identifier.last_add[pid] = s.ts
        tf = self.identifier.tracks.setdefault(key, TrackFaces())
        tf.added += 1
        self.stats["added"] += 1
        self.stats["staff_photo"] = self.stats.get("staff_photo", 0) + 1
        logger.info("{} trek {}: xodim {} yuzi boshqa kamera tasdig'i bilan saqlandi", key[0],
                    key[1], p.get("name"))  # fmt: skip

    def _store(self, db: Session, person_id: int, obs: FaceObs, camera_id: str,
               as_id: int | None = None) -> None:  # fmt: skip
        f = repo.add_face(
            db, person_id, obs.vector, quality=obs.quality, pose=obs.pose, image=obs.aligned,
            camera_id=camera_id, source="auto", vector2=obs.vector2,
        )  # fmt: skip
        self.gallery.add(f.id, person_id if as_id is None else as_id, self._vector(obs))
