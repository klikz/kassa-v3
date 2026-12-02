"""Web testlari uchun yordamchilar."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import text

from app.storage.db import SessionLocal, get_engine
from app.storage.models import User, UserRole
from app.web.security import CSRF_HEADER, get_redis, hash_password
from tests.conftest import TEST_DB
from tests.test_migrations import ROOT

_migrated = False


def migrate() -> None:
    global _migrated
    if not _migrated:
        cfg = Config(str(ROOT / "alembic.ini"))
        cfg.set_main_option("sqlalchemy.url", TEST_DB)
        command.upgrade(cfg, "head")
        _migrated = True


def clean() -> None:
    eng = get_engine()
    with eng.begin() as c:
        tables = c.execute(
            text("select tablename from pg_tables where schemaname='public' "
                 "and tablename <> 'alembic_version'")
        ).scalars().all()  # fmt: skip
        c.execute(text(f"truncate {', '.join(tables)} restart identity cascade"))
    r = get_redis()
    keys = list(r.scan_iter("kassa3:*"))
    if keys:
        r.delete(*keys)


def make_user(username: str, role: UserRole, password: str = "parol1234", active=True) -> User:
    with SessionLocal() as db:
        u = User(
            username=username,
            password_hash=hash_password(password),
            role=role,
            is_active=active,
        )
        db.add(u)
        db.commit()
        return u


class Client(TestClient):
    csrf: str = ""

    def login(self, username: str, password: str = "parol1234"):
        r = self.post("/api/auth/login", json={"username": username, "password": password})
        if r.status_code == 200:
            self.csrf = r.json()["csrf"]
            self.headers[CSRF_HEADER] = self.csrf
        return r


@pytest.fixture
def client() -> Iterator[Client]:
    from app.web.main import create_app

    migrate()
    clean()
    with Client(create_app(serve_frontend=False)) as c:
        yield c
