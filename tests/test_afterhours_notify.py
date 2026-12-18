"""Telegram xabar matnlari va ishdan tashqari nazoratning vision bosqichi."""

from datetime import UTC, datetime, time, timedelta
from types import SimpleNamespace

import numpy as np

from app.notify.messages import event_text
from app.storage.models import Camera, Event, EventType, Person, PersonRole, PersonSession
from tests.conftest import requires_db

AT = datetime(2026, 11, 29, 18, 30, 5, tzinfo=UTC)


def test_after_hours_text_unknown_person():
    e = Event(id=7, type=EventType.after_hours, at=AT, camera_id="cam-general",
              data={"reason": "ikki kamerada"})  # fmt: skip
    txt = event_text(e, camera=Camera(id="cam-general", name="Umumiy"), panel_url="http://p:8800/")
    assert txt.startswith("🚨 <b>Ishdan tashqari vaqtda xonada odam</b>")
    assert "kamera: Umumiy" in txt and "Noma'lum" in txt and "Tasdiq: ikki kamerada" in txt
    assert AT.astimezone().strftime("%H:%M:%S") in txt
    assert '<a href="http://p:8800/events/7">Panelda ochish</a>' in txt


def test_desk_event_text_with_person_method_confidence_and_escaping():
    p = Person(id=3, name="Ali <Vali>", role=PersonRole.guest)
    s = PersonSession(id=12, ambiguous=True)
    e = Event(id=1, type=EventType.desk_take, at=AT, till=1, camera_id="cam-k1-cashier",
              methods=["KIYIM"], confidence=0.87)  # fmt: skip
    txt = event_text(e, person=p, session=s)
    assert "1-kassa, kamera: cam-k1-cashier" in txt
    assert "<b>Ali &lt;Vali&gt;</b> (mehmon), sessiya S12 (noaniq)" in txt
    assert "Tanish usuli: kiyim, ishonch 87%" in txt and "Hodisa ishonchi: 87%" in txt


def test_session_close_and_camera_recovered_text():
    e = Event(id=2, type=EventType.session_close, at=AT, data={"duration_s": 754,
              "reason": "exit_line"})  # fmt: skip
    txt = event_text(e, person=Person(name="Dilshod", role=PersonRole.cashier))
    assert "Sessiya tugadi" in txt and "Davomiyligi: 12 daq 34 s" in txt
    assert "eshikdan chiqdi" in txt
    c = Event(id=3, type=EventType.camera_offline, at=AT, ended_at=AT + timedelta(minutes=2))
    txt = event_text(c, recovered=True)
    assert txt.startswith("✅ <b>Kamera qayta ulandi</b>") and "davomiyligi: 2 daq 0 s" in txt
    assert "Noma'lum" not in txt


def _track(tid, person=None, gid=None):
    data = {}
    if person:
        data["person"] = person
    if gid:
        data["floor"] = {"gid": gid, "x": 1, "y": 1}
    return SimpleNamespace(id=tid, box=np.array([100, 50, 200, 300.0]), det_index=0, data=data)


@requires_db
def test_after_hours_stage_records_and_alerts(client):
    from app.notify.telegram import SETTINGS_KEY, TelegramSettings
    from app.storage.db import SessionLocal
    from app.storage.models import Schedule, TelegramChat, TelegramChatStatus, TelegramMessage
    from app.storage.settings import put_setting
    from app.vision.afterhours import AfterHoursStage

    with SessionLocal() as db:
        for wd in range(5):
            db.add(Schedule(weekday=wd, start=time(9), end=time(18)))
        put_setting(db, SETTINGS_KEY, TelegramSettings(enabled=True, silent_mode=False,
                                                       bot_token="x"))  # fmt: skip
        db.add(
            TelegramChat(
                chat_id=-1,
                title="Nazorat",
                kind="group",
                member_status="member",
                status=TelegramChatStatus.approved,
                event_types=["after_hours"],
            )
        )
        staff = Person(name="Ali", role=PersonRole.cashier)
        db.add(staff)
        db.commit()
        staff_id = staff.id
    now = {"t": datetime(2026, 11, 30, 23, 0)}  # dushanba 23:00 (ishdan tashqari)
    asked = []
    st = AfterHoursStage(SessionLocal, clock=lambda: now["t"],
                         activator=lambda sids, at: asked.append((sids, at)) or {})  # fmt: skip
    frame = np.zeros((360, 640, 3), np.uint8)
    stranger = _track(1, gid=5)
    worker = _track(2, person={"person_id": staff_id, "name": "Ali", "role": "kassir",
                               "method": "YUZ", "conf": 0.9})  # fmt: skip
    stranger.data["session"] = {"sid": 7, "id": None}
    worker.data["session"] = {"sid": 8, "id": None}
    for i in range(80):  # 8 s, ikkalasi yurib boradi
        for t in (stranger, worker):
            t.box = np.array([100 + i * 5, 50, 200 + i * 5, 300.0])
        st.process([("cam-general", frame, [stranger, worker])], 1000 + i * 0.1)
    with SessionLocal() as db:
        evs = db.query(Event).order_by(Event.id).all()
        assert [e.type.value for e in evs] == ["after_hours", "after_hours"]
        unknown = next(e for e in evs if e.person_id is None)
        known = next(e for e in evs if e.person_id == staff_id)
        assert unknown.data["alerted"] and unknown.data["track"] == "g5" and unknown.image_path
        assert known.data["alerted"]  # ishdan tashqari: xodim haqida ham xabar
        msgs = db.query(TelegramMessage).order_by(TelegramMessage.id).all()
        assert {m.event_id for m in msgs} == {unknown.id, known.id}
        assert all("Ishdan tashqari" in m.text for m in msgs)
        assert any("Ali" in m.text for m in msgs if m.event_id == known.id)
    assert st.stats == {"recorded": 2, "alerts": 2}
    (call,) = asked  # xodimga sessiya ochilmaydi; vaqt - hodisa yozilgan payt
    assert call[0] == [7] and 1002.9 < call[1] < 1003.2
    # ish vaqtida hech narsa yozilmaydi
    now["t"] = datetime(2026, 11, 30, 10, 0)
    st2 = AfterHoursStage(SessionLocal, clock=lambda: now["t"])
    for i in range(80):
        st2.process([("cam-general", frame, [_track(9)])], 2000 + i * 0.1)
    assert st2.stats == {"recorded": 0, "alerts": 0}


def test_after_hours_stage_ignores_static_phantom():
    """Tungi IR da odam deb olingan stol: qimirlamaydi, treki qayta ochiladi -> hodisa yo'q."""
    from app.logic.schedule import Interval
    from app.vision.afterhours import AfterHoursStage

    st = AfterHoursStage(None, clock=lambda: datetime(2026, 11, 30, 23, 0))
    st.weekly = [Interval(wd, time(9), time(18)) for wd in range(5)]
    frame = np.zeros((360, 640, 3), np.uint8)
    ts = 1000.0
    for gid in range(20, 30):  # har biri 10 s ko'rinadi, keyin yangi raqam bilan qaytadi
        t = _track(gid, gid=gid)
        for i in range(100):
            jitter = (i % 3) - 1  # Kalman ramkasining kichik tebranishi
            t.box = np.array([100 + jitter, 50, 200 + jitter, 300.0])
            st.process([("cam-k1-cashier", frame, [t])], ts)
            ts += 0.1
        ts += 2.0
    assert st.stats == {"recorded": 0, "alerts": 0}
    walker = _track(99, gid=99)  # haqiqiy odam: yurib kiradi
    for i in range(50):
        walker.box = np.array([100 + i * 6, 50, 200 + i * 6, 300.0])
        st.process([("cam-k1-cashier", frame, [walker])], ts + i * 0.1)
    assert st.stats["recorded"] == 1
