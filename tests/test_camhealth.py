"""Kamera salomatligi: uzilish, qotish, to'silish, surilish (sun'iy kadrlar)."""

import cv2
import numpy as np

from app.logic.camhealth import CameraHealth, HealthSettings, MotionRef, frame_stats, light_mode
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
    kw = {"frozen_s": 3, "blocked_s": 2, "moved_s": 2, "clear_s": 2, "moved_clear_s": 2,
          "move_every_s": 1, **kw}  # fmt: skip
    return HealthSettings(**kw)


def shifted(img, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderValue=(120, 120, 120))


WARM = 12  # 0.5 s qadam, har 1 s o'lchov: 6 kadr -> tayanch (median 5 kadr) olinadi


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
    _, t = run(h, [noisy(BASE) for _ in range(WARM)])  # tayanch kadr olinadi
    assert h.refs
    moved = shifted(BASE, 30, 12)  # ~5% siljish
    ch, _ = run(h, [noisy(moved) for _ in range(12)], t0=t)
    assert [(c.kind, c.started) for c in ch] == [("camera_moved", True)]
    assert h.conds["camera_moved"].value > 0.03


def test_small_jitter_is_not_moved():
    h = CameraHealth("cam", cfg())
    _, t = run(h, [noisy(BASE) for _ in range(WARM)])
    jit = shifted(BASE, 2, 1)
    ch, _ = run(h, [noisy(jit) for _ in range(12)], t0=t)
    assert ch == []


def test_reference_is_median_without_passerby():
    """Tayanch olinayotganda o'tib ketgan "odam" medianada o'chadi."""
    h = CameraHealth("cam", cfg())
    frames = [noisy(BASE) for _ in range(WARM)]
    frames[4] = frames[4].copy()
    cv2.rectangle(frames[4], (200, 50), (320, 350), (10, 200, 30), -1)
    run(h, frames)
    (ref,) = h.refs.values()
    assert np.abs(ref.ref.astype(int) - BASE.astype(int)).mean() < 3


def test_garbage_transform_is_rejected():
    """Butunlay boshqa sahna (yoki odam yuzini moslab qo'ygan RANSAC): siljish o'lchanmaydi."""
    ref = MotionRef(BASE)
    assert ref.shift(noisy(scene(seed=7))) is None
    assert ref.shift(noisy(BASE)) < 0.005


def test_zoom_and_huge_shift_are_rejected():
    ref = MotionRef(BASE)
    zoom = cv2.resize(BASE, None, fx=1.5, fy=1.5)[: BASE.shape[0], : BASE.shape[1]]
    assert ref.shift(zoom) is None
    assert (
        MotionRef(BASE, cfg=HealthSettings(move_max_frac=0.05)).shift(shifted(BASE, 60, 0)) is None
    )


def test_person_boxes_are_masked_and_crowd_skips_measurement():
    h = CameraHealth("cam", cfg())
    _, t = run(h, [noisy(BASE) for _ in range(WARM)])
    # kadrning yarmini "odam" egallagan: o'lchanmaydi, hodisa yo'q
    crowd = BASE.copy()
    crowd[:, :400] = scene(seed=3)[:, :400]
    out = []
    for _ in range(12):
        t += 0.5
        out += h.tick(t, True, noisy(crowd), t, boxes=[(0, 0, 400, 360)])
    assert out == [] and h.conds["camera_moved"].since is None


def test_threshold_flapping_gives_single_event_with_hysteresis():
    """0.02 atrofida tebranish: bir marta boshlanadi, 0.01 dan tushmaguncha tugamaydi."""
    h = CameraHealth("cam", cfg(moved_s=3, moved_clear_s=3))
    _, t = run(h, [noisy(BASE) for _ in range(WARM)])
    a, b = shifted(BASE, 18, 0), shifted(BASE, 11, 0)  # ~0.028 va ~0.017 (kadr eni 640)
    ch, t = run(h, [noisy(a) for _ in range(12)], t0=t)
    assert [(c.kind, c.started) for c in ch] == [("camera_moved", True)]
    ch, t = run(h, [noisy(b if i % 4 < 2 else a) for i in range(40)], t0=t)
    assert ch == []
    ch, _ = run(h, [noisy(BASE) for _ in range(12)], t0=t)
    assert [(c.kind, c.started) for c in ch] == [("camera_moved", False)]


def test_short_move_shorter_than_moved_s_gives_no_event():
    h = CameraHealth("cam", cfg(moved_s=20))
    _, t = run(h, [noisy(BASE) for _ in range(WARM)])
    ch, t = run(h, [noisy(shifted(BASE, 30, 12)) for _ in range(20)], t0=t)  # 10 s
    ch2, _ = run(h, [noisy(BASE) for _ in range(20)], t0=t)
    assert ch == [] and ch2 == []


def test_day_and_ir_have_separate_references():
    h = CameraHealth("cam", cfg())
    _, t = run(h, [noisy(BASE) for _ in range(WARM)])
    ir = cv2.cvtColor(cv2.cvtColor(BASE, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    ir = cv2.convertScaleAbs(ir, alpha=0.6, beta=40)
    assert light_mode(BASE) == "day" and light_mode(ir) == "ir"
    ch, _ = run(h, [noisy(ir) for _ in range(WARM)], t0=t)
    assert ch == [] and set(h.refs) == {"day", "ir"}


def test_reset_references_ends_active_move():
    h = CameraHealth("cam", cfg())
    _, t = run(h, [noisy(BASE) for _ in range(WARM)])
    run(h, [noisy(shifted(BASE, 30, 12)) for _ in range(12)], t0=t)
    assert "camera_moved" in h.active()
    ch = h.reset_references(t + 100)
    assert ch is not None and not ch.started and h.refs == {} and h.active() == []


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


def test_health_stage_saves_and_restores_reference(tmp_path):
    from app.vision.healthstage import HealthStage, request_reset

    st = HealthStage(["cam-general"], None, None, cfg(), data_dir=tmp_path)
    t = 1000.0
    for _ in range(WARM):
        st.observe("cam-general", noisy(BASE))
        t += 0.6
        st.tick({"cam-general": True}, t)
    saved = tmp_path / "camhealth" / "cam-general_day.jpg"
    assert saved.exists()
    st2 = HealthStage(["cam-general"], None, None, cfg(), data_dir=tmp_path)
    assert "day" in st2.cams["cam-general"].refs  # qayta ishga tushganda tiklandi
    request_reset(tmp_path, "cam-general")
    st2.tick({"cam-general": True}, t + 100)
    assert not saved.exists() and st2.cams["cam-general"].refs == {}
    assert not (tmp_path / "camhealth" / "cam-general.reset").exists()


@requires_db
def test_health_stage_telegram_cooldown_and_silent_recovery(client):
    """Ikkinchi surilish cheklov ichida: hodisa yoziladi, Telegramga ketmaydi, "joyiga
    qaytdi" ham yuborilmaydi."""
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
                            event_types=["camera_moved"]))  # fmt: skip
        db.commit()
    st = HealthStage(["cam-general"], SessionLocal, None, cfg(notify_cooldown_s=3600))
    t = 1000.0

    def feed(img, n):
        nonlocal t
        for _ in range(n):
            st.observe("cam-general", noisy(img))
            t += 0.5
            st.tick({"cam-general": True}, t)

    moved = shifted(BASE, 30, 12)
    feed(BASE, WARM)
    for _ in range(2):
        feed(moved, 12)
        feed(BASE, 12)
    with SessionLocal() as db:
        evs = db.query(Event).order_by(Event.id).all()
        assert [e.type.value for e in evs] == ["camera_moved", "camera_moved"]
        assert all(e.ended_at is not None for e in evs)
        assert [e.data["notified"] for e in evs] == [True, False]
        msgs = [m.text for m in db.query(TelegramMessage).order_by(TelegramMessage.id)]
        assert len(msgs) == 2 and "surilgan" in msgs[0] and "joyiga qaytdi" in msgs[1]
    # qayta ishga tushganda ham cheklov saqlanadi
    st2 = HealthStage(["cam-general"], SessionLocal, None, cfg(notify_cooldown_s=3600))
    assert ("cam-general", "camera_moved") in st2.last_notify
