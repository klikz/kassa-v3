import numpy as np
import pytest

from app.logic import calibration
from app.logic.floorplan import default_plan
from tests.conftest import requires_db
from tests.webutil import Client

pytestmark = requires_db


@pytest.fixture
def admin(client: Client) -> Client:
    client.login("admin", "admin123")
    return client


def _plan_json():
    return default_plan().model_dump(mode="json")


# Soxta kamera: chizma (m) -> kadr (0..1) perspektiv
H_P2I = np.array([[0.11, 0.02, 0.05], [0.005, 0.13, 0.02], [0.004, 0.03, 1.0]])


def _points():
    plan = np.array([[x, y] for x in (1, 4, 7) for y in (1, 3, 5)], dtype=float)
    img = calibration.apply(H_P2I, plan)
    return img.tolist(), plan.tolist()


def test_default_plan_before_save(admin: Client):
    r = admin.get("/api/floorplan").json()
    assert r["id"] is None and r["version"] == 0
    cams = {c["camera_id"] for c in r["data"]["cameras"]}
    assert cams == {"cam-general", "cam-k1-customer", "cam-k1-cashier"}
    assert "gaps" in admin.get("/api/floorplan/coverage").json()


def test_versions_and_calibration_flow(admin: Client):
    r = admin.post("/api/floorplan", json={"data": _plan_json(), "comment": "boshlang'ich"})
    assert r.status_code == 201 and r.json()["version"] == 1

    img, plan = _points()
    r = admin.put(
        "/api/calibrations/cam-k1-cashier/floor",
        json={"image_points": img, "plan_points": plan, "image_size": [3840, 2160]},
    )
    assert r.status_code == 200, r.text
    assert r.json()["ok"] and r.json()["error_m"] < 0.01 and r.json()["method"] == "loo"

    zones = admin.get("/api/cameras/cam-k1-cashier/zones").json()
    auto = [z for z in zones if z["auto"]]
    assert {"desk", "cashier_side", "customer_side"} <= {z["purpose"] for z in auto}

    # yangi versiya: kalibrovka ko'chadi, avtomatik zonalar qayta hosil bo'ladi
    data = _plan_json()
    data["desks"][0]["x"] = 3.0
    r = admin.post("/api/floorplan", json={"data": data})
    assert r.json()["version"] == 2
    cals = admin.get("/api/calibrations").json()
    assert [c["camera_id"] for c in cals] == ["cam-k1-cashier"]
    assert cals[0]["floorplan_id"] == r.json()["id"]
    versions = admin.get("/api/floorplan/versions").json()
    assert [v["version"] for v in versions] == [2, 1]
    assert [v["is_active"] for v in versions] == [True, False]

    # manual zonalarni saqlash avtomatiklarni o'chirmaydi
    manual = [{"name": "m", "purpose": "ignore", "kind": "polygon",
               "points": [[0, 0], [0.1, 0], [0.1, 0.1]]}]  # fmt: skip
    admin.put("/api/cameras/cam-k1-cashier/zones", json=manual)
    zones = admin.get("/api/cameras/cam-k1-cashier/zones").json()
    assert any(z["auto"] for z in zones) and any(not z["auto"] for z in zones)

    assert admin.delete("/api/calibrations/cam-k1-cashier/floor").status_code == 204
    zones = admin.get("/api/cameras/cam-k1-cashier/zones").json()
    assert not any(z["auto"] for z in zones)


def test_calibration_requires_floorplan_and_valid_points(admin: Client):
    img, plan = _points()
    body = {"image_points": img, "plan_points": plan}
    assert admin.put("/api/calibrations/cam-general/floor", json=body).status_code == 409
    admin.post("/api/floorplan", json={"data": _plan_json()})
    bad = {"image_points": img[:4], "plan_points": plan[:5]}
    assert admin.put("/api/calibrations/cam-general/floor", json=bad).status_code == 422
    line = {"image_points": [[0, 0], [0.1, 0.1], [0.2, 0.2], [0.3, 0.3]], "plan_points": plan[:4]}
    assert admin.post("/api/calibrations/preview", json=line).status_code == 422


def test_invalid_floorplan_rejected(admin: Client):
    data = _plan_json()
    data["cameras"].append(data["cameras"][0])
    assert admin.post("/api/floorplan", json={"data": data}).status_code == 422
