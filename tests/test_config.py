from app.config import Settings


def test_camera_seeds_have_k1_ips(monkeypatch):
    for key in ("CAM_GENERAL_HOST", "CAM_K1_CUSTOMER_HOST", "CAM_K1_CASHIER_HOST"):
        monkeypatch.delenv(key, raising=False)
    seeds = {c.id: c for c in Settings(_env_file=None).camera_seeds()}
    assert seeds["cam-general"].host == "192.168.0.52"
    assert seeds["cam-k1-customer"].host == "192.168.0.24"
    assert seeds["cam-k1-cashier"].host == "192.168.0.21"
    assert seeds["cam-k1-cashier"].role == "cashier"
    assert seeds["cam-general"].till is None


def test_password_not_in_repr():
    s = Settings(_env_file=None, camera_password="sir")
    assert "sir" not in repr(s)
