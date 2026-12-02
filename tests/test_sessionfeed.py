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
        bot_token="T", bot_id=1, **cfg))  # fmt: skip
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
                                        Camera.role.in_(["cashier", "customer"])
                                        ).count()  # fmt: skip
        assert n_cam and kinds == ["open", "summary", *["video"] * n_cam, "close"]
        rows = db.query(TelegramMessage).order_by(TelegramMessage.id).all()
        assert all(r.reply_to_id == rows[0].id for r in rows[1:])
        opening, listing, close = rows[0].text, rows[1].text, rows[-1].text
        assert "×2" in listing and listing.count("Mijoz stoldan oldi") == 2
        assert "Mehmon #1</b> (1-tashrif)" in listing and "Kassir: aniqlanmadi" in listing
        assert "oldi-berdi" not in listing and "Sessiya yopildi" in listing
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
        assert _kinds(db) == ["open", "summary", "close"]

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
        assert "sessiyasi yo'q" in db.query(TelegramMessage).one().text
        db.query(TelegramMessage).delete()
        other = _session(db, 10)
        e.session_id = other.id
        db.commit()
        assert notify_event(db, e) == 0  # sessiyasi bor: faqat zanjirda
        e.session_id = None
        db.commit()
        put_setting(db, "telegram", TelegramSettings(
            bot_token="T", session_feed=False))  # fmt: skip
        db.commit()
        assert notify_event(db, e) == 1  # zanjir o'chiq: eskicha
        assert sessionfeed.plan(db, NOW) == 0


def _ev(kind, sec, i=0):
    return Event(id=i, type=kind, at=NOW + timedelta(seconds=sec))


def test_group_only_consecutive_same_events():
    t, p = EventType.desk_take, EventType.desk_put
    events = [_ev(t, 0), _ev(t, 100), _ev(p, 110), _ev(t, 120), _ev(t, 400)]
    assert [len(g) for g in sessionfeed.group_events(events, 120)] == [2, 1, 1, 1]
    lines = [sessionfeed.event_line(g) for g in sessionfeed.group_events(events, 120)]
    assert len(lines) == 4 and "×2" in lines[0] and "×" not in lines[1]
    # qo'l uchrashuvlari orasi 2 s dan ko'p bo'lsa alohida (salomlashish, keyin pul)
    h = EventType.hand_contact
    assert len(sessionfeed.group_events([_ev(h, 0), _ev(h, 1), _ev(h, 30)], 120)) == 2


def test_event_lines_say_who_gave_and_which_camera_saw():
    def line(kind, **data):
        e = _ev(EventType(kind), 0)
        e.data = data
        return sessionfeed.event_line([e], {5: "Vali"})

    both = {"views": ["cashier", "customer"]}
    assert line("hand_contact", from_role="cashier", **both).endswith(
        "Qo'llar uchrashdi (ikkala kamera tasdiqladi)"
    )
    assert "faqat mijoz kamerasi" in line("handshake", views=["customer"])
    odd = line("money_transfer", from_role="other", giver_person_id=5, **both)
    assert "⚠️ Pul oldi-berdi" in odd and "bergan: kassir emas (Vali)" in odd
    assert line("desk_pass", from_role="cashier", to_role="customer").endswith(
        "Stol orqali: kassirdan mijozga"
    )
    assert "kimniki ekani noaniq" in line("desk_take", to_role="customer", ambiguous=True)


@requires_db
def test_meets_carry_buttons_and_label_comes_back(client: Client, monkeypatch, tmp_path):
    """Uchrashuv xabari ostidagi tugma: hodisa turi, baholash va namunalar yangilanadi."""
    from app.notify.telegram import poll_updates
    from app.storage.models import EventReview, LabelSample

    monkeypatch.setattr(sessionfeed, "_session_dir", lambda sid: tmp_path / str(sid))
    with SessionLocal() as db:
        _setup(db, send_video=False)
        s = _session(db, 100, till=1)
        s.status, s.ended_at = SessionStatus.closed, NOW
        e = Event(type=EventType.hand_contact, at=NOW - timedelta(seconds=90), session_id=s.id,
                  status=EventStatus.confirmed, data={"views": ["cashier"]})  # fmt: skip
        db.add(e)
        db.flush()
        for kind in ("hand", "video"):
            db.add(LabelSample(kind=kind, event_id=e.id, at=NOW, image_path="x", data_path="x"))
        db.commit()
        sessionfeed.plan(db, NOW + timedelta(seconds=20))
        assert _kinds(db) == ["open", "summary", "meet", "close"]
        row = db.query(TelegramMessage).filter_by(kind="meet").one()
        eid, mid = e.id, row.id

    calls, updates = [], []

    def api(req):
        method = req.url.path.rsplit("/", 1)[-1]
        calls.append((method, req.content.decode(errors="replace")))
        result = updates if method == "getUpdates" else {"message_id": 900 + len(calls)}
        return httpx.Response(200, json={"ok": True, "result": result})

    http = httpx.Client(transport=httpx.MockTransport(api))
    with SessionLocal() as db:
        for _ in range(3):
            process_queue(db, http)
    assert any("inline_keyboard" in b and f"lbl%3A{mid}%3Am" in b for _m, b in calls)

    def press(code, chat=42, uid=1):
        updates[:] = [{"update_id": uid, "callback_query": {
            "id": "q", "data": f"lbl:{mid}:{code}", "from": {"first_name": "Aziz"},
            "message": {"message_id": 5, "chat": {"id": chat}}}}]  # fmt: skip
        calls.clear()
        with SessionLocal() as db:
            poll_updates(db, http)
        return [b for m, b in calls if m == "answerCallbackQuery"][0]

    assert "ruxsat" in press("m", chat=77, uid=1)  # ruxsatsiz chat
    with SessionLocal() as db:
        assert db.get(Event, eid).type is EventType.hand_contact
    press("m", uid=2)
    with SessionLocal() as db:
        got = db.get(Event, eid)
        assert got.type is EventType.money_transfer and got.status is EventStatus.changed
        assert {x.label for x in db.query(LabelSample)} == {"pul_berish"}
        assert "Aziz" in db.query(EventReview).one().comment
    assert any(m == "editMessageReplyMarkup" for m, _b in calls)
    press("x", uid=3)  # fikridan qaytdi: hodisa emas
    with SessionLocal() as db:
        got = db.get(Event, eid)
        assert got.type is EventType.hand_contact and got.status is EventStatus.rejected
        assert {x.label for x in db.query(LabelSample)} == {"hodisa_emas"}
    press("h", uid=4)
    with SessionLocal() as db:
        got = db.get(Event, eid)
        assert got.type is EventType.handshake and got.status is EventStatus.changed


@requires_db
def test_refused_video_becomes_a_note_and_chain_goes_on(client: Client, monkeypatch, tmp_path):
    monkeypatch.setattr(sessionfeed, "_session_dir", lambda sid: tmp_path / str(sid))
    clip = tmp_path / "v.mp4"
    clip.write_bytes(b"x")
    with SessionLocal() as db:
        _setup(db)
        s = _session(db, 100)
        s.status, s.ended_at = SessionStatus.closed, NOW
        _shown(db, s, -50)
        db.commit()
        sessionfeed.plan(db, NOW + timedelta(seconds=20))
        for m in db.query(TelegramMessage).filter_by(kind="video"):
            m.media_type, m.media_path = "video", str(clip)
            m.next_try_at = NOW - timedelta(hours=1)
        db.commit()

    def api(req):
        if "sendVideo" in str(req.url):
            return httpx.Response(400, json={"description": "file is too big"})
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})

    http = httpx.Client(transport=httpx.MockTransport(api))
    with SessionLocal() as db:
        for _ in range(8):
            process_queue(db, http)
        rows = db.query(TelegramMessage).order_by(TelegramMessage.id).all()
        assert all(m.status.value == "sent" for m in rows)
        assert all("Video yuborilmadi" in m.text for m in rows if m.kind == "video")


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
        assert _kinds(db) == ["open", "summary", "meet", "album", "close"]
        album = db.query(TelegramMessage).filter_by(kind="album").one()
        photos = album.meta["album"]
        assert len(photos) == 1  # takrori bitta; qo'yish va bir kamerali o'tish yo'q
        marked = cv2.imread(photos[0])
        assert abs(int(marked[360, 640, 0]) - 90) < 6 and marked[10, 10, 0] < 75
        text = db.query(TelegramMessage).filter_by(kind="summary").one().text
        assert "Kassir: Kassa 1" in text and "Hodisa: pul oldi-berdi" in text
        close = db.query(TelegramMessage).filter_by(kind="close").one().text
        assert "1× pul oldi-berdi" in close and "2× stoldan olish" in close
        assert "stolga" not in text and "kassir tomoniga" not in text
        assert text.index("Pul oldi-berdi") > text.index("Mijoz stoldan oldi")  # vaqt tartibida
        http = httpx.Client(transport=httpx.MockTransport(up))
        for _ in range(4):
            process_queue(db, http)
    methods = [m for m, _ in sent]
    assert methods == ["sendMessage", "sendMessage", "sendPhoto", "sendPhoto", "sendMessage"]
    assert b"inline_keyboard" in sent[2][1] and b"reply_to_message_id" in sent[2][1]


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
        assert {db.get(Camera, m.meta["camera_id"]).role.value for m in videos} == {
            "cashier", "customer"}  # fmt: skip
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
            db.add(
                Camera(id="c1", name="K1", role="customer", source_kind="file", source_path="/x")
            )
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
        db.add(
            Event(
                type=EventType.desk_cross,
                at=NOW - timedelta(seconds=90),
                session_id=quiet.id,
                status=EventStatus.confirmed,
                data={"cameras": ["a"]},
            )
        )  # bitta kamera ko'rgan oddiy o'tish
        _shown(db, busy, -90)
        db.commit()
        sessionfeed.plan(db, NOW + timedelta(seconds=20))
        assert {m.session_id for m in db.query(TelegramMessage)} == {busy.id}
        video = db.query(TelegramMessage).filter_by(kind="video").first()
        assert video.meta["start"] == busy.started_at.timestamp()
        assert video.meta["end"] == busy.ended_at.timestamp() + 10  # chiqqandan 10 s keyin
        assert video.text.startswith("🎥 ") and f"#s{busy.id}" in video.text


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
        assert _kinds(db) == ["open", "summary", "close"]
        rows = db.query(TelegramMessage).order_by(TelegramMessage.id).all()
        assert "Ishdan tashqari vaqt" in rows[0].text
        assert "Ishdan tashqari vaqtda odam" in rows[1].text


@requires_db
def test_new_chat_gets_no_old_sessions(client: Client, monkeypatch, tmp_path):
    """Keyin ruxsat berilgan chatga undan oldin tugagan sessiyalar yuborilmaydi (12 soatlik
    hammasi yangi chatga yog'ilib ketardi), keyin tugaganlari ketadi."""
    monkeypatch.setattr(sessionfeed, "_session_dir", lambda sid: tmp_path / str(sid))
    with SessionLocal() as db:
        _setup(db, send_video=False)
        old = _session(db, 600)
        old.status, old.ended_at = SessionStatus.closed, NOW - timedelta(seconds=500)
        _shown(db, old, -550)
        db.add(TelegramChat(chat_id=43, title="Yangi", kind="group",
                            status=TelegramChatStatus.approved,
                            approved_at=NOW - timedelta(seconds=100)))  # fmt: skip
        db.commit()
        sessionfeed.plan(db, NOW)
        chats = {m.chat_id for m in db.query(TelegramMessage)}
        assert chats == {"42"}  # eski sessiya faqat avvaldan bor chatga
        new = _session(db, 60)
        new.status, new.ended_at = SessionStatus.closed, NOW - timedelta(seconds=30)
        _shown(db, new, -50)
        db.commit()
        sessionfeed.plan(db, NOW)
        got = {(m.session_id, m.chat_id) for m in db.query(TelegramMessage).filter_by(kind="close")}
        assert got == {(old.id, "42"), (new.id, "42"), (new.id, "43")}


@requires_db
def test_approving_a_chat_records_when(client: Client):
    with SessionLocal() as db:
        db.add(TelegramChat(chat_id=44, title="P", kind="group"))
        db.commit()
        pk = db.query(TelegramChat).filter_by(chat_id=44).one().id
    client.login("admin", "admin123")
    r = client.patch(f"/api/settings/telegram/chats/{pk}", json={"status": "approved"})
    assert r.status_code == 200
    with SessionLocal() as db:
        first = db.get(TelegramChat, pk).approved_at
        assert first is not None and abs((first - datetime.now(UTC)).total_seconds()) < 60
    client.patch(f"/api/settings/telegram/chats/{pk}", json={"status": "approved"})
    with SessionLocal() as db:
        assert db.get(TelegramChat, pk).approved_at == first  # qayta saqlash vaqtni surmaydi


@requires_db
def test_video_is_rendered_once_for_all_chats(client: Client, monkeypatch, tmp_path):
    """Ikki chat: video bir marta tayyorlanadi. Qayta tayyorlash bir xil nomli fayllarni o'chirib
    yozadi va birinchi chatning hali yuborilmagan videosi yo'qolishi mumkin edi."""
    monkeypatch.setattr(sessionfeed, "_session_dir", lambda sid: tmp_path / str(sid))
    calls = []

    def fake_render(rec, out, cam, start, end, tag=""):
        calls.append(cam)
        out.mkdir(parents=True, exist_ok=True)
        for old in out.glob(f"{cam}{tag}_*.mp4"):
            old.unlink()
        parts = [out / f"{cam}{tag}_{i:02d}.mp4" for i in range(2)]
        for p in parts:
            p.write_bytes(f"{len(calls)}".encode())
        return parts

    monkeypatch.setattr(sessionfeed, "render", fake_render)
    with SessionLocal() as db:
        _setup(db)
        db.add(TelegramChat(chat_id=43, title="Ikkinchi", kind="group",
                            status=TelegramChatStatus.approved))  # fmt: skip
        s = _session(db, 100)
        s.status, s.ended_at = SessionStatus.closed, NOW - timedelta(seconds=60)
        _shown(db, s, -50)
        db.commit()
        sessionfeed.plan(db, NOW)
        for m in db.query(TelegramMessage).filter_by(media_type="render"):
            m.next_try_at = NOW - timedelta(hours=1)
        db.commit()
        while sessionfeed.render_one(db):
            pass
        cams = {m.meta["camera_id"] for m in db.query(TelegramMessage).filter_by(kind="video")}
        assert sorted(calls) == sorted(cams)  # har kamera bir marta
        videos = db.query(TelegramMessage).filter_by(kind="video").all()
        by_chat = {}
        for v in videos:
            assert v.media_type == "video"
            by_chat.setdefault(v.chat_id, set()).add(v.media_path)
        assert by_chat["42"] == by_chat["43"] and len(by_chat["42"]) == 2 * len(cams)
        assert {v.meta["part"] for v in videos} == {0, 1}
