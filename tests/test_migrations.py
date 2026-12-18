from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect

from tests.conftest import TEST_DB, requires_db

ROOT = Path(__file__).resolve().parents[1]
TABLES = {
    "users", "persons", "face_embeddings", "appearance_samples", "sessions", "session_links",
    "tracks", "events", "event_reviews", "cameras", "zones", "floorplans", "calibrations",
    "label_samples",
    "schedules", "holidays", "settings", "audit_log", "telegram_queue", "person_distinct",
}  # fmt: skip


@requires_db
def test_upgrade_downgrade_cycle():
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", TEST_DB)
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")
    eng = create_engine(TEST_DB)
    assert set(inspect(eng).get_table_names()) >= TABLES
    command.downgrade(cfg, "base")
    assert not TABLES & set(inspect(eng).get_table_names())
    command.upgrade(cfg, "head")
    eng.dispose()


def test_dry_run_session_does_not_persist():
    import os

    import pytest

    if not os.environ.get("TEST_DATABASE_URL"):
        pytest.skip("TEST_DATABASE_URL berilmagan")
    from app.storage.db import DryRunSessionLocal, SessionLocal
    from app.storage.models import Person

    with DryRunSessionLocal() as db:
        p = Person(name="sinov")
        db.add(p)
        db.commit()
        assert p.id is not None  # flush bo'ldi
    with SessionLocal() as db:
        assert db.query(Person).filter_by(name="sinov").count() == 0
