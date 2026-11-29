"""Kamera salomatligi: uzilish, qotish, to'silish, surilish (sun'iy kadrlar)."""

import cv2
import numpy as np

from app.logic.camhealth import CameraHealth, HealthSettings, frame_stats
from tests.conftest import requires_db


def scene(seed=0, w=640, h=360):
    r = np.random.default_rng(seed)
    img = np.full((h, w, 3), 120, np.uint8)
    for _ in range(60):
        x, y = int(r.integers(0, w - 40)), int(r.integers(0, h - 40))
        cv2.rectangle(img, (x, y), (x + int(r.integers(10, 60)), y + int(r.integers(10, 60))),
                      tuple(int(c) for c in r.integers(0, 255, 3)), -1)  # fmt: skip
    return img


BASE = scene()
RNG = np.random.default_rng(1)


def noisy(img):
    return np.clip(img.astype(np.int16) + RNG.integers(-4, 5, img.shape), 0, 255).astype(np.uint8)


def run(h, frames, t0=0.0, dt=0.5, connected=True):
    out = []
    t = t0
    for f in frames:
        t += dt
        out += h.tick(t, connected, f, t if f is not None else None)
    return out, t


def cfg(**kw):
    return HealthSettings(frozen_s=3, blocked_s=2, moved_s=2, clear_s=2, move_every_s=1, **kw)


def test_normal_noise_gives_no_events():
    h = CameraHealth("cam", cfg())
    ch, _ = run(h, [noisy(BASE) for _ in range(40)])
    assert ch == [] and h.active() == []


def test_frozen_then_recovered():
    h = CameraHealth("cam", cfg())
    run(h, [noisy(BASE) for _ in range(4)])
    frozen = noisy(BASE)
    ch, t = run(h, [frozen] * 10, t0=2.0)
    assert [(c.kind, c.started) for c in ch] == [("camera_frozen", True)]
    ch, _ = run(h, [noisy(BASE) for _ in range(8)], t0=t)
    assert [(c.kind, c.started) for c in ch] == [("camera_frozen", False)]


def test_blocked_lens():
    h = CameraHealth("cam", cfg())
    run(h, [noisy(BASE) for _ in range(6)])
    dark = noisy(np.full_like(BASE, 15))
    ch, _ = run(h, [noisy(dark) for _ in range(8)], t0=3.0)
    kinds = [(c.kind, c.started) for c in ch]
    assert ("camera_blocked", True) in kinds and "camera_frozen" not in [k for k, _ in kinds]
    assert frame_stats(dark).std < 6


def test_partly_covered_by_object_drops_edges():
    h = CameraHealth("cam", cfg())
    run(h, [noisy(BASE) for _ in range(20)])
    cover = BASE.copy()
    cover[:, : int(BASE.shape[1] * 0.92)] = (60, 60, 60)  # kadrning 92% i yopildi
    ch, _ = run(h, [noisy(cover) for _ in range(8)], t0=10.0)
    assert ("camera_blocked", True) in [(c.kind, c.started) for c in ch]


def test_camera_moved():
    h = CameraHealth("cam", cfg())
    run(h, [noisy(BASE) for _ in range(4)])  # tayanch kadr olinadi
    M = np.float32([[1, 0, 30], [0, 1, 12]])  # ~5% siljish
    moved = cv2.warpAffine(BASE, M, (BASE.shape[1], BASE.shape[0]), borderValue=(120, 120, 120))
    ch, _ = run(h, [noisy(moved) for _ in range(12)], t0=2.0)
    assert [(c.kind, c.started) for c in ch] == [("camera_moved", True)]
    assert h.conds["camera_moved"].value > 0.03


def test_small_jitter_is_not_moved():
    h = CameraHealth("cam", cfg())
    run(h, [noisy(BASE) for _ in range(4)])
    M = np.float32([[1, 0, 2], [0, 1, 1]])
    jit = cv2.warpAffine(BASE, M, (BASE.shape[1], BASE.shape[0]), borderValue=(120, 120, 120))
    ch, _ = run(h, [noisy(jit) for _ in range(12)], t0=2.0)
    assert ch == []


def test_offline_when_disconnected_or_no_frames():
    h = CameraHealth("cam", cfg(offline_s=3))
    run(h, [noisy(BASE) for _ in range(4)])
    ch, t = run(h, [None] * 14, t0=2.0)  # kadr kelmay qoldi
    assert [(c.kind, c.started) for c in ch] == [("camera_offline", True)]
    ch, _ = run(h, [noisy(BASE) for _ in range(8)], t0=t)
    assert ("camera_offline", False) in [(c.kind, c.started) for c in ch]
    h2 = CameraHealth("cam", cfg(offline_s=3))
    ch, _ = run(h2, [noisy(BASE) for _ in range(10)], connected=False)
    assert ("camera_offline", True) in [(c.kind, c.started) for c in ch]


@requires_db
def test_health_stage_writes_events_and_telegram(client):
    from app.notify.telegram import SETTINGS_KEY, TelegramSettings
    from app.storage.db import SessionLocal
    from app.storage.models import Event, TelegramChat, TelegramChatStatus, TelegramMessage
    from app.storage.settings import put_setting
    from app.vision.healthstage import HealthStage

    with SessionLocal() as db:
        put_setting(db, SETTINGS_KEY, TelegramSettings(enabled=True, silent_mode=False,
                                                       bot_token="x"))  # fmt: skip
        db.add(TelegramChat(chat_id=-100, title="Nazorat", kind="group",
                            status=TelegramChatStatus.approved, member_status="member",
                            event_types=["camera_offline"]))  # fmt: skip
        db.commit()
    st = HealthStage(["cam-general"], SessionLocal, None, cfg(offline_s=2))
    t = 1000.0
    for _ in range(4):
        st.observe("cam-general", noisy(BASE))
        t += 0.6
        st.tick({"cam-general": True}, t)
    for _ in range(6):
        t += 0.6
        st.tick({"cam-general": False}, t)
    for _ in range(6):
        st.observe("cam-general", noisy(BASE))
        t += 0.6
        st.tick({"cam-general": True}, t)
    with SessionLocal() as db:
        (e,) = db.query(Event).all()
        assert e.type.value == "camera_offline" and e.camera_id == "cam-general"
        assert e.ended_at is not None and e.ended_at > e.at
        msgs = [m.text for m in db.query(TelegramMessage).order_by(TelegramMessage.id)]
        assert len(msgs) == 2 and "Kamera uzildi" in msgs[0] and "qayta ulandi" in msgs[1]


def test_quiet_room_with_weak_sensor_noise_is_not_frozen():
    """Bo'sh xona, kuchsiz shovqin (tungi IR yozuvdagi kabi kadr farqi ~0.05): qotish emas."""
    h = CameraHealth("cam", cfg())
    quiet = [np.clip(BASE.astype(np.int16) + RNG.integers(-1, 2, BASE.shape), 0, 255)
             .astype(np.uint8) for _ in range(40)]  # fmt: skip
    ch, _ = run(h, quiet)
    assert ch == []
