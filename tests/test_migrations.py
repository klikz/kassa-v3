from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect

from tests.conftest import TEST_DB, requires_db

ROOT = Path(__file__).resolve().parents[1]
TABLES = {
    "users", "persons", "face_embeddings", "appearance_samples", "sessions", "session_links",
    "tracks", "events", "event_reviews", "cameras", "zones", "floorplans", "calibrations",
    "schedules", "holidays", "settings", "audit_log", "telegram_queue",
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
