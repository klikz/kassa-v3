"""2-bosqichda qo'l harakati modeli (T5.3) va re-ID adapteri (T5.4): kichik sun'iy ONNX bilan."""

from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper

from app.logic import handfeat as hf
from app.logic.desk import DeskEvent, DeskSettings
from tests.conftest import requires_db
from tests.test_desk import ZONES, person


def hand_onnx(path, winner: int) -> None:
    """action = mean(frames) * W: doimiy ravishda `winner` sinf (rasm kirishi bilan)."""
    n = len(hf.HAND_CLASSES)
    w = np.zeros((1, n), np.float32)
    b = np.zeros((n,), np.float32)
    b[winner] = 5.0
    nodes = [
        helper.make_node("ReduceMean", ["frames"], ["m"], axes=[1, 2, 3], keepdims=0),
        helper.make_node("Unsqueeze", ["m", "ax"], ["m1"]),
        helper.make_node("MatMul", ["m1", "W"], ["a1"]),
        helper.make_node("Add", ["a1", "B"], ["action"]),
    ]
    g = helper.make_graph(
        nodes, "hand",
        [helper.make_tensor_value_info("frames", TensorProto.FLOAT,
                                       ["n", 3 * hf.N_FRAMES, hf.SIZE, hf.SIZE])],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, ["n", n])],
        [onnx.numpy_helper.from_array(w, "W"), onnx.numpy_helper.from_array(b, "B"),
         onnx.numpy_helper.from_array(np.array([1], np.int64), "ax")],
    )  # fmt: skip
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    p = m.metadata_props.add()
    p.key, p.value = "classes", ",".join(hf.HAND_CLASSES)
    onnx.save(m, str(path))


def history(t0=100.0, n=20):
    img = np.full((400, 600, 3), 90, np.uint8)
    jpg = cv2.imencode(".jpg", img)[1].tobytes()
    a = person(1, "cashier", (0.5, 0.49), staff=True).kps.astype(np.float32)
    b = person(2, "customer", (0.51, 0.51)).kps.astype(np.float32)
    info = {"hands": True, "contact": True, "cross": False,
            "people": [(1, "cashier", a), (2, "customer", b)]}  # fmt: skip
    return [(t0 + i * 0.1, jpg, info) for i in range(n)]


def verifier(tmp_path, winner):
    from app.vision.handaction import HandActionModel, HandActionVerifier

    hand_onnx(tmp_path / "hand.onnx", winner)
    return HandActionVerifier(HandActionModel(tmp_path / "hand.onnx"))


def test_verifier_changes_type(tmp_path):
    v = verifier(tmp_path, hf.HAND_CLASSES.index("pul_berish"))
    ev = DeskEvent("hand_contact", 100.5, 101.0, [], 0.7)
    r = v.verify(ev, {"cam-k1-cashier": history(), "cam-k1-customer": history()}, DeskSettings())
    assert r["verdict"] == "confirmed" and r["type"] == "money_transfer"
    assert r["action"] == "pul_berish" and r["score"] > 0.9
    assert r["cameras_used"] == ["cam-k1-cashier", "cam-k1-customer"]
    # boshqa hodisalar qoidalar bo'yicha
    take = DeskEvent("desk_take", 100.5, 101.0, [], 0.7)
    assert "action" not in v.verify(take, {"c": history()}, DeskSettings())


def test_verifier_rejects_no_event_and_handles_missing_frames(tmp_path):
    v = verifier(tmp_path, hf.HAND_CLASSES.index("hodisa_emas"))
    ev = DeskEvent("hand_contact", 100.5, 101.0, [], 0.7)
    r = v.verify(ev, {"cam-k1-cashier": history()}, DeskSettings())
    assert r["verdict"] == "rejected" and r["action"] == "hodisa_emas"
    r = v.verify(ev, {"cam-k1-cashier": history(t0=50.0)}, DeskSettings())  # oynada kadr yo'q
    assert r["model"] == "ma'lumot yetarli emas" and r["verdict"] in ("confirmed", "rejected")


def test_reid_adapter_space(tmp_path):
    from app.vision.reid import AppearanceExtractor, ReidAdapter

    w = np.eye(4, 3, dtype=np.float32)
    g = helper.make_graph(
        [helper.make_node("MatMul", ["x", "W"], ["y"])], "a",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["n", 3])],
        [onnx.numpy_helper.from_array(w, "W")],
    )  # fmt: skip
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    onnx.save(m, str(tmp_path / "reid_adapter_x.onnx"))
    ad = ReidAdapter(tmp_path / "reid_adapter_x.onnx")
    y = ad(np.array([[3, 4, 0, 9]], np.float32))
    np.testing.assert_allclose(y, [[0.6, 0.8, 0.0]], atol=1e-6)

    class Base:
        name, dim = "reid_base", 4

    assert AppearanceExtractor(Base(), adapter=ad).space_name == "reid_base+reid_adapter_x"
    assert AppearanceExtractor(Base()).space_name == "reid_base"


@requires_db
def test_desk_stage_money_transfer(client, tmp_path):
    from types import SimpleNamespace

    from app.notify.telegram import SETTINGS_KEY, TelegramSettings
    from app.storage.db import SessionLocal
    from app.storage.models import (
        Event,
        LabelSample,
        TelegramChat,
        TelegramChatStatus,
        TelegramMessage,
        Zone,
    )
    from app.storage.settings import put_setting
    from app.vision.deskstage import DeskStage

    with SessionLocal() as db:
        for z in ZONES:
            db.add(Zone(camera_id="cam-k1-cashier", name=z["purpose"], purpose=z["purpose"],
                        kind="line" if z["purpose"] == "desk_divider" else "polygon",
                        points=z["points"], auto=True))  # fmt: skip
        put_setting(db, SETTINGS_KEY, TelegramSettings(enabled=True, silent_mode=False,
                                                       bot_token="x"))  # fmt: skip
        db.add(TelegramChat(chat_id=-5, title="Nazorat", kind="group", member_status="member",
                            status=TelegramChatStatus.approved,
                            event_types=["money_transfer"]))  # fmt: skip
        db.commit()
    st = DeskStage(SessionLocal, background=False,
                   verifier=verifier(tmp_path, hf.HAND_CLASSES.index("pul_berish")))  # fmt: skip
    frame = np.full((400, 600, 3), 90, np.uint8)
    W, H = 600, 400

    def tracks_for(people):
        ts, kps = [], []
        for i, p in enumerate(people):
            k = p.kps.copy()
            k[:, 0] *= W
            k[:, 1] *= H
            kps.append(k)
            data = {"person": {"role": "kassir", "person_id": None}} if p.staff else {}
            ts.append(SimpleNamespace(id=p.track_id, det_index=i, box=p.box * [W, H, W, H],
                                      data=data))  # fmt: skip
        return ts, np.array(kps)

    t = 100.0
    for _ in range(40):
        tr, k = tracks_for([person(1, "cashier", (0.5, 0.49), staff=True),
                            person(2, "customer", (0.51, 0.51))])  # fmt: skip
        st.process([("cam-k1-cashier", frame, tr, k)], t)
        t += 0.05
    for _ in range(30):
        st.process([("cam-k1-cashier", frame, [], None)], t)
        t += 0.05
    with SessionLocal() as db:
        (e,) = db.query(Event).all()
        assert e.type.value == "money_transfer" and e.status.value == "changed"
        assert e.stage2_result["stage1_type"] == "hand_contact" and e.severity == 3
        assert e.stage2_result["action"] == "pul_berish"
        (m,) = db.query(TelegramMessage).all()
        assert "Pul uzatildi" in m.text
        # o'qitish uchun rasm namunasi saqlandi (taklif - model natijasi)
        (ls,) = db.query(LabelSample).all()
        assert ls.event_id == e.id and ls.camera_id == "cam-k1-cashier" and ls.label is None
        assert ls.suggestion == "pul_berish" and ls.suggestion_source == "model"
        assert Path(ls.image_path).is_file() and Path(ls.data_path).is_file()
        assert ls.split in ("train", "val", "test")
    # belgilash API
    client.login("admin", "admin123")
    st_ = client.get("/api/labeling/stats").json()
    assert st_["unlabeled"] == 1 and st_["classes"][0]["target"] == 200
    page = client.get("/api/labeling/samples").json()
    assert page["total"] == 1 and page["items"][0]["suggestion"] == "pul_berish"
    sid = page["items"][0]["id"]
    img = client.get(f"/api/labeling/samples/{sid}/image")
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    assert client.put(f"/api/labeling/samples/{sid}", json={"label": "xato"}).status_code == 422
    r = client.put(f"/api/labeling/samples/{sid}", json={"label": "qol_berish"}).json()
    assert r["label"] == "qol_berish" and r["labeled_by"] == "admin"
    st_ = client.get("/api/labeling/stats").json()
    counts = {c["id"]: c["count"] for c in st_["classes"]}
    assert st_["unlabeled"] == 0 and counts["qol_berish"] == 1
    lab = client.get(
        "/api/labeling/samples", params={"state": "labeled", "label": "qol_berish"}
    ).json()
    assert lab["total"] == 1
