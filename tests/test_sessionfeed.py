"""Telegramda sessiya zanjiri: rejalashtirish, javoblar, video qismlari (tarmoqsiz)."""

import subprocess
from datetime import UTC, datetime, timedelta

import cv2
import httpx
import numpy as np

from app.notify import sessionfeed
from app.notify.messages import notify_event
from app.notify.sessionvideo import render, windows
from app.notify.telegram import TelegramSettings, process_queue
from app.storage.db import SessionLocal
from app.storage.models import (
    Camera,
    Event,
    EventStatus,
    EventType,
    Person,
    PersonRole,
    PersonSession,
    SessionCloseReason,
    SessionStatus,
    TelegramChat,
    TelegramChatStatus,
    TelegramMessage,
)
from app.storage.settings import put_setting
from tests.conftest import requires_db
from tests.webutil import Client

NOW = datetime.now(UTC)


def test_windows_long_session_keeps_head_and_tail():
    assert windows(0, 600) == [(0, 600)]
    assert windows(0, 3600) == [(0, 600), (3000, 3600)]


def test_render_makes_h264_parts(tmp_path, monkeypatch):
    from app.notify import sessionvideo

    start = datetime.now().replace(microsecond=0) - timedelta(seconds=60)
    cam = tmp_path / "rec" / "cam"
    cam.mkdir(parents=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc=size=640x360:rate=10:duration=12", "-c:v", "libx264", "-g", "10",
                    str(cam / start.strftime("%Y%m%d-%H%M%S.mkv"))], check=True)  # fmt: skip
    monkeypatch.setattr(sessionvideo, "PART_S", 5)
    parts = render(tmp_path / "rec", tmp_path / "out", "cam", start.timestamp(),
                   start.timestamp() + 12)  # fmt: skip
    assert len(parts) >= 2
    codec = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=codec_name", "-of", "csv=p=0", str(parts[0])],
                           capture_output=True, text=True, check=True).stdout.strip()  # fmt: skip
    assert codec == "h264"


def _setup(db, **cfg):
    put_setting(db, "telegram", TelegramSettings(
        enabled=True, silent_mode=False, bot_token="T", bot_id=1, **cfg))  # fmt: skip
    put_setting(db, sessionfeed.STATE_KEY,
                sessionfeed.FeedState(since=NOW - timedelta(hours=1)))  # fmt: skip
    db.add(TelegramChat(chat_id=42, title="G", kind="group", status=TelegramChatStatus.approved,
                        event_types=["session_open", "desk_take", "after_hours"]))  # fmt: skip


def _session(db, age_s, person=None, **kw):
    s = PersonSession(status=SessionStatus.open, started_at=NOW - timedelta(seconds=age_s),
                      person_id=person.id if person else None, **kw)  # fmt: skip
    db.add(s)
    db.flush()
    return s


def _shown(db, s, sec=0):
    """Zanjirga chiqadigan (tasdiqlangan, ko'rsatiladigan) hodisa."""
    db.add(Event(type=EventType.desk_take, at=NOW + timedelta(seconds=sec), session_id=s.id,
                 status=EventStatus.confirmed, confidence=0.9))  # fmt: skip


def _kinds(db):
    return [m.kind for m in db.query(TelegramMessage).order_by(TelegramMessage.id)]


@requires_db
def test_thread_open_events_close_and_video(client: Client, monkeypatch, tmp_path):
    monkeypatch.setattr(sessionfeed, "_session_dir", lambda sid: tmp_path / str(sid))
    with SessionLocal() as db:
        _setup(db)
        s = _session(db, 5)
        db.commit()
        assert sessionfeed.plan(db, NOW + timedelta(seconds=30)) == 0  # ochiq: hech narsa
        guest = Person(name="Mehmon #1", role=PersonRole.guest)
        db.add(guest)
        db.flush()
        s.person_id = guest.id
        for i, sec in enumerate((0, 10, 200)):  # birinchi ikkitasi ketma-ket takror
            db.add(Event(type=EventType.desk_take, at=NOW + timedelta(seconds=sec),
                         session_id=s.id, status=EventStatus.confirmed, confidence=0.9,
                         data={"i": i}))  # fmt: skip
        db.add(Event(type=EventType.desk_take, at=NOW + timedelta(seconds=210), session_id=s.id,
                     status=EventStatus.rejected))  # fmt: skip
        db.commit()
        sessionfeed.plan(db, NOW + timedelta(seconds=220))
        assert _kinds(db) == []
        s.status, s.ended_at = SessionStatus.closed, NOW + timedelta(seconds=230)
        s.close_reason = SessionCloseReason.exit_line
        db.commit()
        sessionfeed.plan(db, NOW + timedelta(seconds=360))
        kinds = _kinds(db)
        n_cam = db.query(Camera).filter(Camera.record.is_(True),
                                        Camera.role == "customer").count()  # fmt: skip
        assert n_cam and kinds == ["open", "album", *["video"] * n_cam, "close"]
        rows = db.query(TelegramMessage).order_by(TelegramMessage.id).all()
        assert all(r.reply_to_id == rows[0].id for r in rows[1:])
        opening, listing, close = rows[0].text, rows[1].text, rows[-1].text
        assert "×2" in listing and listing.count("Mijoz stoldan narsa oldi") == 2
        assert "Hodisalar</b> (3)" in listing
        assert "Mehmon #1</b> (1-tashrif)" in opening and "Kassir: aniqlanmadi" in opening
        assert "oldi-berdi" not in close and "eshikdan chiqdi" in close
        assert "3× stoldan olish" in close
        assert opening.startswith("🟢") and close.startswith("🔴")
        assert all(f"#s{s.id}" in r.text for r in (rows[0], rows[1], rows[-1]))
        assert sessionfeed.plan(db, NOW + timedelta(seconds=400)) == 0

        # video tayyorlash: yozuv yo'q -> urinishlardan keyin matn xabarga aylanadi
        def boom(*_a, **_k):
            raise FileNotFoundError("yozuv yo'q")

        monkeypatch.setattr(sessionfeed, "render", boom)
        video = rows[2]
        for _ in range(sessionfeed.MAX_RENDER_ATTEMPTS):
            video.next_try_at = NOW - timedelta(hours=1)
            db.commit()
            for other in rows[3:-1]:
                other.next_try_at = NOW + timedelta(hours=1)
            db.commit()
            assert sessionfeed.render_one(db)
        assert video.media_type is None and "tayyorlab bo'lmadi" in video.text


@requires_db
def test_replies_wait_for_root_and_use_its_message_id(client: Client, monkeypatch, tmp_path):
    monkeypatch.setattr(sessionfeed, "_session_dir", lambda sid: tmp_path / str(sid))
    with SessionLocal() as db:
        _setup(db, send_video=False)
        guest = Person(name="Mehmon #2", role=PersonRole.guest)
        db.add(guest)
        db.flush()
        s = _session(db, 100, guest)
        s.status, s.ended_at = SessionStatus.closed, NOW
        _shown(db, s, -50)
        db.commit()
        sessionfeed.plan(db, NOW + timedelta(seconds=20))
        assert _kinds(db) == ["open", "album", "close"]

    sent = []

    def up(req):
        sent.append(req.content.decode(errors="replace"))
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 500 + len(sent)}})

    def down(_req):
        raise httpx.ConnectError("yo'q")

    http = httpx.Client(transport=httpx.MockTransport(down))
    with SessionLocal() as db:
        assert process_queue(db, http)["sent"] == 0  # ildiz ketmadi: javob ham kutadi
        for m in db.query(TelegramMessage):
            m.next_try_at = m.created_at
        db.commit()
        http = httpx.Client(transport=httpx.MockTransport(up))
        process_queue(db, http)
        process_queue(db, http)
    assert len(sent) == 3 and all("reply_to_message_id=501" in x for x in sent[1:])


@requires_db
def test_staff_not_sent_short_unknown_sent_and_no_duplicates(client: Client):
    with SessionLocal() as db:
        _setup(db)
        staff = Person(name="Kassir", role=PersonRole.cashier)
        db.add(staff)
        db.flush()
        _session(db, 100, staff)
        short = _session(db, 100)
        short.status, short.ended_at = SessionStatus.closed, NOW - timedelta(seconds=90)
        _shown(db, short, -95)
        e = Event(type=EventType.desk_take, at=NOW, status=EventStatus.confirmed)
        db.add(e)
        db.commit()
        assert sessionfeed.plan(db, NOW) > 0  # qisqa notanish sessiya ham yuboriladi
        assert {m.session_id for m in db.query(TelegramMessage)} == {short.id}
        assert sessionfeed.plan(db, NOW) == 0
        db.query(TelegramMessage).delete()
        db.query(Event).filter_by(session_id=short.id).delete()
        db.commit()
        db.delete(short)
        db.commit()
        # sessiyasi aniqlanmagan hodisa zanjirga tushmaydi: alohida xabar bo'lib ketadi
        assert notify_event(db, e) == 1
        assert "sessiyasi aniqlanmadi" in db.query(TelegramMessage).one().text
        db.query(TelegramMessage).delete()
        other = _session(db, 10)
        e.session_id = other.id
        db.commit()
        assert notify_event(db, e) == 0  # sessiyasi bor: faqat zanjirda
        e.session_id = None
        db.commit()
        put_setting(db, "telegram", TelegramSettings(
            enabled=True, silent_mode=False, bot_token="T", session_feed=False))  # fmt: skip
        db.commit()
        assert notify_event(db, e) == 1  # zanjir o'chiq: eskicha
        assert sessionfeed.plan(db, NOW) == 0


def _ev(kind, sec, i=0):
    return Event(id=i, type=kind, at=NOW + timedelta(seconds=sec))


def test_group_only_consecutive_same_events():
    t, p = EventType.desk_take, EventType.desk_put
    events = [_ev(t, 0), _ev(t, 100), _ev(p, 110), _ev(t, 120), _ev(t, 400)]
    assert [len(g) for g in sessionfeed.group_events(events, 120)] == [2, 1, 1, 1]
    lines = sessionfeed.timeline(sessionfeed.group_events(events, 120))
    assert len(lines) == 4 and "×2" in lines[0] and "×" not in lines[1]
    cut = sessionfeed.timeline(sessionfeed.group_events(events, 0), limit=80)
    assert cut[-1].startswith("… yana")


@requires_db
def test_album_money_first_one_picture_per_group(client: Client, monkeypatch, tmp_path):
    monkeypatch.setattr(sessionfeed, "_session_dir", lambda sid: tmp_path / str(sid))
    image = tmp_path / "ev.jpg"
    cv2.imwrite(str(image), np.full((720, 1280, 3), 90, np.uint8))
    sent = []

    def up(req):
        sent.append((req.url.path.rsplit("/", 1)[-1], req.content))
        result = [{"message_id": 900}, {"message_id": 901}] if "MediaGroup" in str(req.url) \
            else {"message_id": 700 + len(sent)}  # fmt: skip
        return httpx.Response(200, json={"ok": True, "result": result})

    with SessionLocal() as db:
        _setup(db, send_video=False)
        guest = Person(name="Mehmon #3", role=PersonRole.guest)
        cashier = Person(name="Kassa 1", role=PersonRole.cashier)
        db.add_all([guest, cashier])
        db.flush()
        s = _session(db, 100, guest)
        persons = [{"role": "cashier", "person_id": cashier.id}, {"role": "customer"}]
        for sec, kind in (
            (0, "desk_take"),
            (20, "desk_take"),
            (40, "desk_put"),
            (60, "money_transfer"),
            (70, "desk_cross"),
        ):
            db.add(
                Event(
                    type=EventType(kind),
                    at=NOW + timedelta(seconds=sec),
                    session_id=s.id,
                    status=EventStatus.confirmed,
                    image_path=str(image),
                    data={"at": [0.5, 0.5], "persons": persons, "cameras": ["a"]},
                )
            )
        s.status, s.ended_at = SessionStatus.closed, NOW + timedelta(seconds=80)
        db.commit()
        sessionfeed.plan(db, NOW + timedelta(seconds=100))
        assert _kinds(db) == ["open", "album", "close"]
        album = db.query(TelegramMessage).filter_by(kind="album").one()
        photos = album.meta["album"]
        assert len(photos) == 3  # pul, stoldan olish, stolga qo'yish (takrori va o'tish yo'q)
        assert photos[0] == str(image) and photos[1] != str(image)  # olish joyi konturli
        marked = cv2.imread(photos[1])
        assert abs(int(marked[360, 640, 0]) - 90) < 6 and marked[10, 10, 0] < 75
        text = album.text
        assert "Kassir: Kassa 1" in db.query(TelegramMessage).filter_by(kind="open").one().text
        close = db.query(TelegramMessage).filter_by(kind="close").one().text
        assert "Pul oldi-berdi" in close and "1× pul uzatish" in close
        assert "stolga narsa qo'ydi" in text and "chegarasidan" not in text
        assert "1× stolga qo'yish" in close
        assert text.index("Pul uzatildi") > text.index("stoldan narsa oldi")  # vaqt tartibida
        http = httpx.Client(transport=httpx.MockTransport(up))
        for _ in range(3):
            process_queue(db, http)
    methods = [m for m, _ in sent]
    assert methods == ["sendMessage", "sendMediaGroup", "sendMessage"]
    body = sent[1][1]
    assert b"attach://p1" in body and b"Hodisalar" in body
    assert b'"reply_to_message_id"' in body or b"reply_to_message_id" in body
    assert b"oldi-berdi" in sent[2][1]


@requires_db
def test_close_is_sent_after_all_videos(client: Client, monkeypatch, tmp_path):
    monkeypatch.setattr(sessionfeed, "_session_dir", lambda sid: tmp_path / str(sid))
    clip = tmp_path / "v.mp4"
    clip.write_bytes(b"video")
    sent = []

    def up(req):
        sent.append(req.url.path.rsplit("/", 1)[-1])
        return httpx.Response(200, json={"ok": True, "result": {"message_id": len(sent)}})

    http = httpx.Client(transport=httpx.MockTransport(up))
    with SessionLocal() as db:
        _setup(db)
        db.add(Camera(id="c1", name="K1", role="customer", source_kind="file", source_path="/x")) \
            if db.get(Camera, "c1") is None else None  # fmt: skip
        guest = Person(name="Mehmon #4", role=PersonRole.guest)
        db.add(guest)
        db.flush()
        s = _session(db, 100, guest)
        s.status, s.ended_at = SessionStatus.closed, NOW
        _shown(db, s, -50)
        db.commit()
        sessionfeed.plan(db, NOW + timedelta(seconds=20))
        process_queue(db, http)
        process_queue(db, http)  # video hali tayyor emas
        assert sent == ["sendMessage", "sendMessage"]  # ochildi, hodisalar
        videos = db.query(TelegramMessage).filter_by(kind="video").all()
        assert {db.get(Camera, m.meta["camera_id"]).role.value for m in videos} == {"customer"}
        monkeypatch.setattr(sessionfeed, "render", lambda *a, **k: [clip])
        for m in videos:
            m.next_try_at = m.created_at
        db.commit()
        while sessionfeed.render_one(db):
            pass
        process_queue(db, http)
        process_queue(db, http)
    assert sent[2:] == ["sendVideo"] * len(videos) + ["sendMessage"]


@requires_db
def test_close_waits_while_video_is_rendering(client: Client, monkeypatch, tmp_path):
    """Tayyorlanayotgan video qatori qulflangan: yopilish xabari baribir undan keyin ketadi."""
    monkeypatch.setattr(sessionfeed, "_session_dir", lambda sid: tmp_path / str(sid))
    clip = tmp_path / "v.mp4"
    clip.write_bytes(b"video")
    sent, during = [], []

    def up(req):
        sent.append(req.url.path.rsplit("/", 1)[-1])
        return httpx.Response(200, json={"ok": True, "result": {"message_id": len(sent)}})

    http = httpx.Client(transport=httpx.MockTransport(up))

    def slow_render(*_a, **_k):
        with SessionLocal() as other:  # notifier asosiy oqimi video tayyorlanayotganda
            process_queue(other, http)
        during.append(list(sent))
        return [clip, clip]

    with SessionLocal() as db:
        _setup(db)
        if db.get(Camera, "c1") is None:
            db.add(Camera(id="c1", name="K1", role="customer", source_kind="file",
                          source_path="/x"))  # fmt: skip
        s = _session(db, 100)
        s.status, s.ended_at = SessionStatus.closed, NOW
        _shown(db, s, -50)
        db.commit()
        sessionfeed.plan(db, NOW + timedelta(seconds=20))
        process_queue(db, http)
        videos = db.query(TelegramMessage).filter_by(media_type="render").all()
        for m in videos:
            m.next_try_at = m.created_at
        db.commit()
        monkeypatch.setattr(sessionfeed, "render", slow_render)
        while sessionfeed.render_one(db):
            pass
        process_queue(db, http)
        process_queue(db, http)
    assert during[0] == ["sendMessage", "sendMessage"]
    assert sent[2:] == ["sendVideo"] * (2 * len(videos)) + ["sendMessage"]


@requires_db
def test_chains_are_not_interleaved(client: Client, monkeypatch, tmp_path):
    monkeypatch.setattr(sessionfeed, "_session_dir", lambda sid: tmp_path / str(sid))
    clip = tmp_path / "v.mp4"
    clip.write_bytes(b"video")
    sent = []

    def up(req):
        sent.append(req.content.decode(errors="replace"))
        return httpx.Response(200, json={"ok": True, "result": {"message_id": len(sent)}})

    http = httpx.Client(transport=httpx.MockTransport(up))
    with SessionLocal() as db:
        _setup(db)
        if db.get(Camera, "c1") is None:
            db.add(Camera(id="c1", name="K1", role="customer", source_kind="file",
                          source_path="/x"))
        for _ in range(2):
            s = _session(db, 100)
            s.status, s.ended_at = SessionStatus.closed, NOW
            _shown(db, s, -50)
        e = Event(type=EventType.desk_take, at=NOW, session_id=s.id, status=EventStatus.pending)
        db.add(e)
        db.commit()
        sessionfeed.plan(db, NOW + timedelta(seconds=20))  # ikkinchisi tekshiruvni kutadi
        assert len({m.session_id for m in db.query(TelegramMessage)}) == 1
        e.status = EventStatus.confirmed
        db.commit()
        sessionfeed.plan(db, NOW + timedelta(seconds=30))
        process_queue(db, http)  # birinchi video tayyor emas: ikkinchi zanjir boshlanmaydi
        assert len(sent) == 2
        monkeypatch.setattr(sessionfeed, "render", lambda *a, **k: [clip, clip])  # 2 qism
        for m in db.query(TelegramMessage).filter_by(media_type="render"):
            m.next_try_at = m.created_at
        db.commit()
        while sessionfeed.render_one(db):
            pass
        for _ in range(3):
            process_queue(db, http)
        order = db.query(TelegramMessage).order_by(TelegramMessage.tg_message_id).all()
        ids = [m.session_id for m in order]
        assert ids == sorted(ids)
        # daqiqalik chegara (20) ichida: birinchi zanjir to'liq, keyingisi tartibida
        assert all(m.tg_message_id for m in order if m.session_id == ids[0])
        first = [m.kind for m in order if m.session_id == ids[0]]
        assert first[0] == "open" and first[-1] == "close"
        parts = [m.meta["part"] for m in order if m.session_id == ids[0] and m.kind == "video"]
        assert parts == [0, 1] * (len(parts) // 2)  # har kamera qismlari ketma-ket


@requires_db
def test_only_sessions_with_shown_events_and_video_from_session_start(client: Client, monkeypatch,
                                                                       tmp_path):  # fmt: skip
    """Hodisasiz (yoki faqat oddiy o'tish) sessiya yuborilmaydi; video sessiya boshidan
    (birinchi hodisadan `pre_event_s` oldin) boshlanadi."""
    monkeypatch.setattr(sessionfeed, "_session_dir", lambda sid: tmp_path / str(sid))
    with SessionLocal() as db:
        _setup(db)
        if db.get(Camera, "c1") is None:
            db.add(Camera(id="c1", name="K1", role="customer", source_kind="file",
                          source_path="/x"))  # fmt: skip
        quiet, busy = _session(db, 100), _session(db, 100)
        for s in (quiet, busy):
            s.status, s.ended_at = SessionStatus.closed, NOW
        db.add(Event(type=EventType.desk_cross, at=NOW - timedelta(seconds=90),
                     session_id=quiet.id, status=EventStatus.confirmed,
                     data={"cameras": ["a"]}))  # bitta kamera ko'rgan oddiy o'tish
        _shown(db, busy, -90)
        db.commit()
        sessionfeed.plan(db, NOW + timedelta(seconds=20))
        assert {m.session_id for m in db.query(TelegramMessage)} == {busy.id}
        video = db.query(TelegramMessage).filter_by(kind="video").first()
        assert video.meta["start"] == busy.started_at.timestamp()
        assert video.meta["end"] == busy.ended_at.timestamp() + 10  # chiqqandan 10 s keyin
        assert video.text.startswith("🎥 K1") and f"#s{busy.id}" in video.text


@requires_db
def test_after_hours_session_is_sent(client: Client, monkeypatch, tmp_path):
    """Ishdan tashqari vaqtdagi begona sessiyasi ham zanjir bo'lib ketadi."""
    monkeypatch.setattr(sessionfeed, "_session_dir", lambda sid: tmp_path / str(sid))
    with SessionLocal() as db:
        _setup(db, send_video=False)
        s = _session(db, 100)
        s.status, s.ended_at = SessionStatus.closed, NOW
        db.add(Event(type=EventType.after_hours, at=NOW - timedelta(seconds=90), session_id=s.id,
                     status=EventStatus.confirmed))  # fmt: skip
        db.commit()
        sessionfeed.plan(db, NOW + timedelta(seconds=20))
        assert _kinds(db) == ["open", "album", "close"]
        rows = db.query(TelegramMessage).order_by(TelegramMessage.id).all()
        assert "Ishdan tashqari vaqt" in rows[0].text
        assert "Ishdan tashqari vaqtda xonada odam" in rows[1].text
