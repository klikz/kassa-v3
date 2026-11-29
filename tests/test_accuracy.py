"""Aniqlik hisoboti, pasayish ogohlantirishi va chegara egri chizig'i."""

from datetime import UTC, datetime, timedelta

from app.logic.accuracy import EventThresholds, Review, report, suggest, threshold_curve
from tests.conftest import requires_db

NOW = datetime(2026, 11, 29, 12, tzinfo=UTC)


def reviews_with_drop():
    out = []
    for w in range(1, 5):  # oldingi 4 hafta: 90% to'g'ri
        for i in range(10):
            out.append(Review("desk_take", "cam-k1-cashier", NOW - timedelta(weeks=w), 0.8, i < 9))
    for i in range(10):  # shu hafta: 50%
        out.append(Review("desk_take", "cam-k1-cashier", NOW - timedelta(hours=1), 0.8, i < 5))
    return out


def test_report_weekly_and_drop():
    rep = report(reviews_with_drop(), 6, NOW)
    (row,) = rep["rows"]
    assert row["total"] == 50 and row["correct"] == 41
    assert row["weekly"][-1] == {"week": rep["weeks"][-1], "correct": 5, "total": 10,
                                 "ratio": 0.5}  # fmt: skip
    assert rep["drops"][0]["was"] == 0.9 and row["drop"] == 40.0
    # kam belgi bo'lsa ogohlantirish yo'q
    few = [r for r in reviews_with_drop() if r.at > NOW - timedelta(days=2)][:5]
    assert report(few, 6, NOW)["drops"] == []


def test_threshold_curve_and_suggest():
    rs = [Review("hand_contact", None, NOW, c / 10, c >= 6) for c in range(10)]
    curve = threshold_curve(rs, steps=10)
    at = {p["threshold"]: p for p in curve}
    assert at[0.0]["precision"] == 0.4 and at[0.0]["recall"] == 1.0
    assert at[0.6]["precision"] == 1.0 and at[0.6]["recall"] == 1.0
    assert at[0.8]["recall"] == 0.5
    assert suggest(curve) == 0.6
    th = EventThresholds(values={"hand_contact": {"*": 0.5, "cam-a": 0.7}})
    assert th.get("hand_contact", "cam-a") == 0.7 and th.get("hand_contact", "x") == 0.5
    assert th.get("desk_take", "x") == 0.0


@requires_db
def test_accuracy_api_and_drop_alert(client):
    from app.logic.accuracy import check_drops
    from app.notify.telegram import SETTINGS_KEY, TelegramSettings
    from app.storage.db import SessionLocal
    from app.storage.models import (
        Event,
        EventReview,
        EventType,
        TelegramChat,
        TelegramChatStatus,
        TelegramMessage,
    )
    from app.storage.settings import put_setting

    now = datetime.now(UTC)
    with SessionLocal() as db:
        put_setting(db, SETTINGS_KEY, TelegramSettings(enabled=True, silent_mode=False,
                                                       bot_token="x"))  # fmt: skip
        db.add(
            TelegramChat(
                chat_id=-9,
                title="N",
                kind="group",
                member_status="member",
                status=TelegramChatStatus.approved,
                event_types=[],
            )
        )
        for w, ok_n in ((3, 9), (2, 9), (1, 9), (0, 4)):
            for i in range(10):
                e = Event(
                    type=EventType.desk_take,
                    at=now - timedelta(weeks=w, hours=1),
                    camera_id="cam-k1-cashier",
                    confidence=0.5 + i * 0.05,
                )
                db.add(e)
                db.flush()
                db.add(EventReview(event_id=e.id, correct=i < ok_n))
        db.commit()
    client.login("admin", "admin123")
    rep = client.get("/api/accuracy", params={"weeks": 6}).json()
    assert rep["rows"][0]["total"] == 40 and rep["drops"][0]["type"] == "desk_take"
    c = client.get("/api/accuracy/curve", params={"type": "desk_take"}).json()
    assert c["reviews"] == 40 and 0 <= c["suggested"] <= 1 and c["current"] == 0
    body = {"values": {"desk_take": {"*": 0.6}}}
    assert client.put("/api/accuracy/thresholds", json=body).status_code == 200
    assert client.get("/api/accuracy/thresholds").json() == body
    with SessionLocal() as db:
        assert check_drops(db) == 1
        db.commit()
        assert check_drops(db) == 0  # bir marta
        (m,) = db.query(TelegramMessage).all()
        assert "Aniqlik pasaydi" in m.text
