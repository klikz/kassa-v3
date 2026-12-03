"""Avtomatik hodisa videolari: yig'ish, baholash, muddati o'tganini o'chirish."""

import subprocess
from datetime import UTC, datetime, timedelta

import pytest

from app.storage import videosamples
from app.storage.db import SessionLocal
from app.storage.models import Event, EventReview, EventStatus, EventType, LabelSample
from tests.conftest import requires_db
from tests.webutil import Client

pytestmark = requires_db
NOW = datetime.now(UTC)


@pytest.fixture
def root(tmp_path, monkeypatch):
    from app.web.routes import labeling

    for mod in (videosamples, labeling):
        monkeypatch.setattr(mod, "video_root", lambda: tmp_path / "video")
    return tmp_path


def _clip(path):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc=size=320x240:rate=5:duration=1", "-c:v", "libx264", str(path)],
                   check=True)  # fmt: skip
    return str(path)


def _event(db, root, kind, at=NOW, cams=("cam-k1-cashier", "cam-k1-customer")):
    e = Event(type=kind, at=at, status=EventStatus.confirmed)
    db.add(e)
    db.flush()
    e.data = {"clips": {c: _clip(root / f"{e.id}_{c}.mp4") for c in cams}}
    db.flush()
    return e


def test_collect_label_and_purge(client: Client, root):
    with SessionLocal() as db:
        desk = _event(db, root, EventType.desk_take)
        hand = _event(db, root, EventType.hand_contact, NOW - timedelta(days=20))
        db.add(LabelSample(kind="hand", event_id=hand.id, at=NOW, image_path="i", data_path="d"))
        other = _event(db, root, EventType.session_open)
        assert videosamples.add_video_sample(db, other) is None
        first = videosamples.add_video_sample(db, desk)
        assert first and videosamples.add_video_sample(db, desk) is None  # takrorlanmaydi
        second = videosamples.add_video_sample(db, hand)
        db.commit()
        ids, desk_id = (first.id, second.id), desk.id
    client.login("admin", "admin123")
    page = client.get("/api/labeling/videos").json()
    assert page["unlabeled"] == {"hand": 1, "desk": 1}
    assert [v["id"] for v in page["items"]] == list(ids)  # yangisi birinchi
    assert page["items"][0]["cameras"] == ["cam-k1-cashier", "cam-k1-customer"]
    r = client.get(f"/api/labeling/videos/{ids[0]}/cam-k1-cashier")
    assert r.status_code == 200 and r.headers["content-type"] == "video/mp4"
    assert client.get(f"/api/labeling/videos/{ids[0]}/nope").status_code == 404
    # stol: to'g'ri/noto'g'ri hodisa belgisi bo'ladi; qo'l sinfi qabul qilinmaydi
    url = f"/api/labeling/videos/{ids[0]}"
    assert client.put(url, json={"label": "pul_berish"}).status_code == 422
    assert client.put(url, json={"label": "notogri"}).status_code == 200
    # qo'l: sinf shu hodisa rasmiga ham o'tadi
    url = f"/api/labeling/videos/{ids[1]}"
    assert client.put(url, json={"label": "pul_berish"}).json()["label"] == "pul_berish"
    assert client.put(url, json={"label": "qol_berish"}).status_code == 200
    with SessionLocal() as db:
        assert db.get(Event, desk_id).status is EventStatus.rejected
        assert db.query(EventReview).one().correct is False
        image = db.query(LabelSample).filter_by(kind="hand").one()
        assert image.label == "qol_berish"
    page = client.get("/api/labeling/videos?state=labeled").json()
    assert page["total"] == 2 and page["counts"]["desk"] == {"notogri": 1}
    # rasm belgilash sahifasiga videolar aralashmaydi
    assert client.get("/api/labeling/stats").json()["labeled"] == 1
    # muddat: faqat belgilanmagan eskisi o'chadi
    client.put(f"/api/labeling/videos/{ids[1]}", json={"label": None})
    with SessionLocal() as db:
        assert videosamples.purge_videos(db, 14, NOW) == 1
        db.commit()
        assert [s.id for s in db.query(LabelSample).filter_by(kind="video")] == [ids[0]]
    assert len(list((root / "video").iterdir())) == 1


def test_retype_wrong_event(client: Client, root):
    with SessionLocal() as db:
        e = _event(db, root, EventType.desk_cross)
        sample = videosamples.add_video_sample(db, e)
        db.commit()
        sid, eid = sample.id, e.id
    client.login("admin", "admin123")
    url = f"/api/labeling/videos/{sid}/type"
    assert client.put(url, json={"event_type": "session_open"}).status_code == 422
    r = client.put(url, json={"event_type": "money_transfer"})
    assert r.status_code == 200
    out = r.json()
    got = (out["event_type"], out["group"], out["label"])
    assert got == ("money_transfer", "hand", "pul_berish")
    with SessionLocal() as db:
        ev = db.get(Event, eid)
        assert ev.type is EventType.money_transfer and ev.status is EventStatus.changed
        assert ev.data["retyped_from"] == "desk_cross" and ev.severity == 3
    # belgilangan: qo'l guruhida "pul_berish" deb hisoblanadi
    counts = client.get("/api/labeling/videos?state=labeled").json()["counts"]
    assert counts["hand"] == {"pul_berish": 1}


def test_back_to_back_repeats_give_one_video(client: Client, root):
    """Bitta harakat bir necha hodisa bo'lib yozilsa (S450: 8 ta "stoldan olish"), video bitta."""

    def take(db, start, end, role="customer", kind=EventType.desk_take):
        e = _event(db, root, kind, NOW + timedelta(seconds=start))
        e.ended_at = NOW + timedelta(seconds=end)
        e.data = {**e.data, "from_role": None, "to_role": role}
        db.flush()
        return videosamples.add_video_sample(db, e) is not None

    with SessionLocal() as db:
        assert take(db, 4.0, 5.0)
        assert not take(db, 6.5, 7.5)  # 2 s ichida: shu harakat
        assert not take(db, 9.0, 10.0)  # zanjir: oraliq kengaygan
        assert not take(db, 1.0, 2.5)  # kechikib tayyor bo'lgan oldingi bo'lak
        assert take(db, 13.0, 14.0)  # uzoqroq: yangi harakat
        assert take(db, 13.0, 14.0, role="cashier")
        assert take(db, 13.0, 14.0, kind=EventType.desk_put)
        db.commit()
        assert db.query(Event).count() == 7
        assert db.query(LabelSample).filter_by(kind="video").count() == 4
