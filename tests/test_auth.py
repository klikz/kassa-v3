import pytest

from app.storage.models import UserRole
from app.web.security import CSRF_HEADER, MAX_FAILS
from tests.conftest import requires_db
from tests.webutil import Client, make_user

pytestmark = requires_db


def test_default_admin_created_on_startup(client: Client):
    r = client.login("admin", "admin123")
    assert r.status_code == 200
    assert r.json()["must_change_password"] is True
    assert r.json()["role"] == "admin"


def test_unauthenticated_is_401(client: Client):
    assert client.get("/api/auth/me").status_code == 401
    assert client.get("/api/users").status_code == 401
    assert client.post("/api/users", json={}).status_code == 401


def test_cookie_flags(client: Client):
    r = client.login("admin", "admin123")
    cookie = r.headers.get_list("set-cookie")
    sess = next(c for c in cookie if c.startswith("kassa3_session="))
    assert "HttpOnly" in sess and "SameSite=strict" in sess


def test_wrong_password_and_rate_limit(client: Client):
    make_user("ali", UserRole.admin)
    for _ in range(MAX_FAILS):
        assert client.login("ali", "xato-parol").status_code == 401
    # to'g'ri parol bilan ham bloklangan
    assert client.login("ali").status_code == 429


def test_logout_revokes_session(client: Client):
    client.login("admin", "admin123")
    assert client.get("/api/auth/me").status_code == 200
    assert client.post("/api/auth/logout").status_code == 204
    assert client.get("/api/auth/me").status_code == 401


def test_csrf_required_for_mutations(client: Client):
    client.login("admin", "admin123")
    del client.headers[CSRF_HEADER]
    body = {"username": "vali", "password": "parol1234", "role": "kuzatuvchi"}
    assert client.post("/api/users", json=body).status_code == 403
    client.headers[CSRF_HEADER] = client.csrf
    assert client.post("/api/users", json=body).status_code == 201


def test_disabled_user_session_dies_immediately(client: Client):
    make_user("kuz", UserRole.viewer)
    viewer = Client(client.app)
    viewer.login("kuz")
    assert viewer.get("/api/auth/me").status_code == 200
    client.login("admin", "admin123")
    uid = viewer.get("/api/auth/me").json()["id"]
    assert client.patch(f"/api/users/{uid}", json={"is_active": False}).status_code == 200
    assert viewer.get("/api/auth/me").status_code == 401
    assert viewer.login("kuz").status_code == 401


def test_role_change_revokes_session(client: Client):
    make_user("kuz", UserRole.viewer)
    viewer = Client(client.app)
    viewer.login("kuz")
    uid = viewer.get("/api/auth/me").json()["id"]
    client.login("admin", "admin123")
    client.patch(f"/api/users/{uid}", json={"role": "admin"})
    assert viewer.get("/api/auth/me").status_code == 401


def test_last_admin_cannot_be_removed(client: Client):
    client.login("admin", "admin123")
    me = client.get("/api/auth/me").json()["id"]
    assert client.patch(f"/api/users/{me}", json={"is_active": False}).status_code == 409
    assert client.patch(f"/api/users/{me}", json={"role": "kuzatuvchi"}).status_code == 409
    make_user("admin2", UserRole.admin)
    assert client.patch(f"/api/users/{me}", json={"role": "kuzatuvchi"}).status_code == 200


def _mutating_routes(app):
    public = {"/api/auth/login", "/api/auth/logout"}
    for path, ops in app.openapi()["paths"].items():
        if path in public:
            continue
        for m in ops:
            if m.upper() not in {"GET", "HEAD", "OPTIONS"}:
                yield m.upper(), path


def test_viewer_gets_403_on_every_mutating_endpoint(client: Client):
    """T1.7: yangi endpoint qo'shilsa ham avtomatik tekshiriladi."""
    make_user("kuz", UserRole.viewer)
    client.login("kuz")
    routes = list(_mutating_routes(client.app))
    assert routes, "o'zgartiruvchi endpointlar topilmadi"
    for method, path in routes:
        url = path
        for part in path.split("/"):
            if part.startswith("{"):
                url = url.replace(part, "1")
        r = client.request(method, url, json={})
        assert r.status_code == 403, f"{method} {path} -> {r.status_code}"


@pytest.mark.parametrize(
    "url",
    [
        "/api/auth/me",
        "/api/users",
        "/api/audit",
        "/api/cameras",
        "/api/schedule",
        "/api/settings/telegram",
        "/api/settings/telegram/chats",
        "/api/settings/face",
        "/api/settings/appearance",
        "/api/settings/staff",
        "/api/settings/retention",
        "/api/settings/sessions",
        "/api/settings/vision",
    ],
)
def test_viewer_can_read_admin_pages(client: Client, url):
    make_user("kuz", UserRole.viewer)
    client.login("kuz")
    assert client.get(url).status_code == 200


@pytest.mark.parametrize("pw", ["short"])
def test_password_policy(client: Client, pw):
    client.login("admin", "admin123")
    r = client.post("/api/users", json={"username": "abc", "password": pw, "role": "admin"})
    assert r.status_code == 422


def test_connections_show_ip_device_and_who_is_online(client: Client):
    from app.web.routes.users import device_label
    from app.web.security import PRESENCE_KEY, get_redis

    chrome = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/140.0 Safari/537.36")  # fmt: skip
    assert device_label(chrome) == "Chrome, Windows"
    assert device_label("") == "noma'lum"
    client.headers["user-agent"] = chrome
    client.login("admin", "admin123")
    rows = client.get("/api/users/connections").json()
    assert len(rows) == 1
    me = rows[0]
    assert me["username"] == "admin" and me["online"] and me["current"]
    assert me["ip"] and me["device"] == "Chrome, Windows" and "token" not in me
    # chiqib ketgan sessiya ro'yxatdan yo'qoladi
    client.post("/api/auth/logout")
    assert not get_redis().hgetall(PRESENCE_KEY)
