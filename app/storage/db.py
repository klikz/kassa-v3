"""SQLAlchemy engine va sessiya."""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache

from sqlalchemy import Engine, MetaData, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings

NAMING = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING)


@lru_cache
def get_engine(url: str | None = None) -> Engine:
    return create_engine(url or get_settings().database_url, pool_pre_ping=True)


@lru_cache
def _session_factory(url: str | None = None) -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(url), expire_on_commit=False)


def SessionLocal() -> Session:  # noqa: N802 - odatiy nom
    return _session_factory()()


def get_db() -> Iterator[Session]:
    """FastAPI dependency."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class DryRunSession(Session):
    """Sinov uchun: o'qish odatdagidek, `commit()` esa hech narsani saqlamaydi (rollback).
    flush bo'ladi, shuning uchun yangi yozuvlar id oladi va kod odatdagidek ishlaydi."""

    def commit(self) -> None:
        self._drop_dangling()
        self.flush()
        self.rollback()

    def _drop_dangling(self) -> None:
        """Oldingi "commit"da yozilib bekor qilingan qatorga havola (masalan, sessiya id) bo'lsa
        havola tozalanadi; havolasiz bo'lmaydigan yangi yozuv esa umuman yozilmaydi."""
        from sqlalchemy import inspect, select

        with self.no_autoflush:
            for obj in list(self.new) + list(self.dirty):
                mapper = inspect(obj).mapper
                for col in mapper.columns:
                    if not col.foreign_keys:
                        continue
                    key = mapper.get_property_by_column(col).key
                    v = getattr(obj, key, None)
                    if not isinstance(v, int):
                        continue
                    ref = next(iter(col.foreign_keys)).column
                    if self.execute(select(ref).where(ref == v).limit(1)).first() is not None:
                        continue
                    if col.nullable:
                        setattr(obj, key, None)
                    elif obj in self.new:
                        self.expunge(obj)
                        break


def DryRunSessionLocal() -> Session:  # noqa: N802
    return DryRunSession(bind=get_engine(), expire_on_commit=False)
