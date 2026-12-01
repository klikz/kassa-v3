"""Sahnalashtirilgan yozuvlar: boshlash/tugatish, sanoq, klip kesish."""

import subprocess
from datetime import datetime, timedelta

from tests.conftest import requires_db
from tests.webutil import Client

pytestmark = requires_db


def _segment(path, start: datetime, seconds=10):
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    f"testsrc=size=320x240:rate=10:duration={seconds}", "-c:v", "libx264",
                    str(path / start.strftime("%Y%m%d-%H%M%S.mkv"))], check=True)  # fmt: skip


def test_staged_flow(client: Client, tmp_path, monkeypatch):
    from app.web.routes import staged

    monkeypatch.setattr(staged, "get_settings", lambda: type("S", (), {"data_dir": tmp_path})())
    monkeypatch.setattr(staged, "EXPORT_DELAY_S", 0)
    client.login("admin", "admin123")
    sc = {s["id"]: s for s in client.get("/api/staged/scenarios").json()}
    assert sc["money"]["done"] == 0 and sc["money"]["target"] == 200
    assert client.post("/api/staged/start", json={"scenario": "nope"}).status_code == 422
    t = client.post("/api/staged/start", json={"scenario": "money", "note": "1"}).json()
    assert client.post("/api/staged/start", json={"scenario": "handshake"}).status_code == 409
    # yozuv fayllari: hozirgi vaqtni qamraydigan segment har kamerada
    now = datetime.now().replace(microsecond=0)
    for cam in ("cam-general", "cam-k1-cashier", "cam-k1-customer"):
        _segment(tmp_path / "recordings" / cam, now - timedelta(seconds=5), seconds=12)
    r = client.post(f"/api/staged/{t['id']}/stop").json()
    assert r["ended_at"] and r["duration_s"] >= 0
    assert client.get("/api/staged/scenarios").json()[0]["done"] == 1
    # to'xtatilgach kliplar o'zi kesiladi
    assert len(client.get("/api/staged/takes").json()[0]["clips"]) == 3
    res = client.post(f"/api/staged/{t['id']}/export").json()
    assert res["errors"] == {} and len(res["take"]["clips"]) == 3
    assert client.get(f"/api/staged/{t['id']}/clip/cam-general").status_code == 200
    # brauzer uchun ko'rinish: H.264, asl klip o'zgarmaydi
    for _ in range(2):  # ikkinchisi keshdan
        r = client.get(f"/api/staged/{t['id']}/clip/cam-general/preview")
        assert r.status_code == 200
    (tmp_path / "p.mp4").write_bytes(r.content)
    codec = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=codec_name", "-of", "csv=p=0", str(tmp_path / "p.mp4")],
                           capture_output=True, text=True, check=True).stdout.strip()  # fmt: skip
    assert codec == "h264"
    assert not list((tmp_path / "staged").rglob("*.part.mp4"))
    assert client.get(f"/api/staged/{t['id']}/clip/nope/preview").status_code == 404
    # xato yozuv: sanoqdan chiqadi
    client.patch(f"/api/staged/{t['id']}", json={"valid": False})
    assert client.get("/api/staged/scenarios").json()[0]["done"] == 0
    assert client.get("/api/staged/takes").json()[0]["valid"] is False
