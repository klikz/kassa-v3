"""Ma'lumotlar bazasi modellari.

Vektorlar (yuz, re-ID) `bytea` sifatida float32 baytlarda saqlanadi, qidiruv xotirada NumPy bilan.
Video, klip va rasmlar diskda, bazada faqat yo'li.
"""

from __future__ import annotations

import enum
from datetime import date, datetime, time
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    LargeBinary,
    SmallInteger,
    String,
    Text,
    Time,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.storage.db import Base

JsonType = JSON().with_variant(JSONB(), "postgresql")


def _enum(cls: type[enum.Enum], name: str) -> Enum:
    return Enum(cls, name=name, values_callable=lambda e: [m.value for m in e])


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


# --- Enumlar ---------------------------------------------------------------


class UserRole(enum.StrEnum):
    admin = "admin"
    viewer = "kuzatuvchi"


class PersonRole(enum.StrEnum):
    cashier = "kassir"
    staff = "kassa_xodimi"
    guest = "mehmon"


class CameraRole(enum.StrEnum):
    general = "general"  # umumiy: eshik, xona, butun tana
    customer = "customer"  # mijoz yuzi
    cashier = "cashier"  # kassirga qaratilgan, mijoz turgan joy asosan shu yerdan


class LinkMethod(enum.StrEnum):
    face = "YUZ"
    appearance = "KIYIM"
    tracking = "KUZATUV"
    location = "JOY"
    manual = "QO'LDA"
    ambiguous = "NOANIQ"


class SessionStatus(enum.StrEnum):
    open = "open"
    closed = "closed"


class SessionCloseReason(enum.StrEnum):
    exit_line = "exit_line"  # chiqish chizig'idan o'tdi
    timeout = "timeout"  # zaxira: N daqiqa ko'rinmadi
    split = "split"  # ikkiga bo'lindi
    merged = "merged"
    manual = "manual"


class EventType(enum.StrEnum):
    session_open = "session_open"
    session_close = "session_close"
    desk_take = "desk_take"  # mijoz stoldan narsa oldi
    desk_put = "desk_put"  # mijoz stolga narsa qo'ydi
    desk_pass = "desk_pass"  # biri stolga qo'ydi, ikkinchisi oldi
    desk_cross = "desk_cross"  # mijoz kassir tomoniga o'tdi / kassir tomonidan oldi
    hand_contact = "hand_contact"  # model tayyor bo'lguncha
    money_transfer = "money_transfer"
    handshake = "handshake"
    item_transfer = "item_transfer"
    after_hours = "after_hours"
    stranger = "stranger"  # xodim bo'lmagan odam kassir joyida
    camera_offline = "camera_offline"
    camera_blocked = "camera_blocked"
    camera_frozen = "camera_frozen"
    camera_moved = "camera_moved"


class EventStatus(enum.StrEnum):
    pending = "pending"  # ikkinchi bosqich tekshiruvini kutmoqda
    confirmed = "confirmed"
    changed = "changed"
    rejected = "rejected"


class ZoneKind(enum.StrEnum):
    polygon = "polygon"
    line = "line"


class Plane(enum.StrEnum):
    floor = "floor"
    desk = "desk"


class TelegramStatus(enum.StrEnum):
    queued = "queued"
    sent = "sent"
    failed = "failed"


class TelegramChatStatus(enum.StrEnum):
    pending = "pending"  # bot qo'shildi, admin hali ruxsat bermagan
    approved = "approved"
    blocked = "blocked"


# --- Foydalanuvchilar ------------------------------------------------------


class User(TimestampMixin, Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True)
    full_name: Mapped[str] = mapped_column(String(128), default="")
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[UserRole] = mapped_column(_enum(UserRole, "user_role"))
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    must_change_password: Mapped[bool] = mapped_column(Boolean, default=False)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


# --- Shaxslar --------------------------------------------------------------


class Person(TimestampMixin, Base):
    __tablename__ = "persons"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(128))  # "Mehmon #N" yoki haqiqiy ism
    role: Mapped[PersonRole] = mapped_column(
        _enum(PersonRole, "person_role"), default=PersonRole.guest
    )
    note: Mapped[str] = mapped_column(Text, default="")
    merged_into_id: Mapped[int | None] = mapped_column(ForeignKey("persons.id"))
    is_deleted: Mapped[bool] = mapped_column(Boolean, default=False)
    face_threshold: Mapped[float | None] = mapped_column(Float)  # shaxsga xos chegara
    first_seen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_seen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    faces: Mapped[list[FaceEmbedding]] = relationship(back_populates="person")


class PersonDistinct(TimestampMixin, Base):
    """Admin "boshqa-boshqa odam" degan juft (`person_a_id` < `person_b_id`): qayta taklif
    qilinmaydi."""

    __tablename__ = "person_distinct"

    person_a_id: Mapped[int] = mapped_column(
        ForeignKey("persons.id", ondelete="CASCADE"), primary_key=True
    )
    person_b_id: Mapped[int] = mapped_column(
        ForeignKey("persons.id", ondelete="CASCADE"), primary_key=True
    )


class FaceEmbedding(TimestampMixin, Base):
    __tablename__ = "face_embeddings"

    id: Mapped[int] = mapped_column(primary_key=True)
    person_id: Mapped[int] = mapped_column(ForeignKey("persons.id", ondelete="CASCADE"), index=True)
    model: Mapped[str] = mapped_column(String(64))  # masalan "sface-2021dec"
    vector: Mapped[bytes] = mapped_column(LargeBinary)
    vector2: Mapped[bytes | None] = mapped_column(LargeBinary)  # ikkinchi model (AuraFace)
    quality: Mapped[float] = mapped_column(Float, default=0.0)
    pose: Mapped[str] = mapped_column(String(32), default="")  # old, chap, o'ng, yuqori, ko'zoynak
    image_path: Mapped[str | None] = mapped_column(String(512))
    camera_id: Mapped[str | None] = mapped_column(ForeignKey("cameras.id", ondelete="SET NULL"))
    source: Mapped[str] = mapped_column(String(16), default="auto")  # auto | upload

    person: Mapped[Person] = relationship(back_populates="faces")


class AppearanceSample(TimestampMixin, Base):
    """Kiyim bo'yicha tanish namunasi: faqat bitta sessiyaga tegishli."""

    __tablename__ = "appearance_samples"

    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("sessions.id", ondelete="CASCADE"), index=True
    )
    camera_id: Mapped[str | None] = mapped_column(ForeignKey("cameras.id", ondelete="SET NULL"))
    model: Mapped[str] = mapped_column(String(64))
    vector: Mapped[bytes] = mapped_column(LargeBinary)
    upper_color: Mapped[list[float] | None] = mapped_column(JsonType)  # Lab yoki histogramma
    lower_color: Mapped[list[float] | None] = mapped_column(JsonType)
    full_body: Mapped[bool] = mapped_column(Boolean, default=True)
    view: Mapped[str] = mapped_column(String(16), default="")  # old, orqa, yon
    image_path: Mapped[str | None] = mapped_column(String(512))
    captured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


# --- Sessiyalar va treklar -------------------------------------------------


class PersonSession(Base):
    """Xonaga kirgan bitta odamning tashrifi."""

    __tablename__ = "sessions"

    id: Mapped[int] = mapped_column(primary_key=True)
    person_id: Mapped[int | None] = mapped_column(
        ForeignKey("persons.id", ondelete="SET NULL"), index=True
    )
    status: Mapped[SessionStatus] = mapped_column(
        _enum(SessionStatus, "session_status"), default=SessionStatus.open, index=True
    )
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    close_reason: Mapped[SessionCloseReason | None] = mapped_column(
        _enum(SessionCloseReason, "session_close_reason")
    )
    faceless: Mapped[bool] = mapped_column(Boolean, default=True)
    ambiguous: Mapped[bool] = mapped_column(Boolean, default=False)
    split_from_id: Mapped[int | None] = mapped_column(ForeignKey("sessions.id"))
    floorplan_id: Mapped[int | None] = mapped_column(ForeignKey("floorplans.id"))
    entry_image_path: Mapped[str | None] = mapped_column(String(512))
    # kassa sessiyasi (`app/desk`): kassa, kassir va xonaga kirgan / chiqqan vaqt
    till: Mapped[int | None] = mapped_column(SmallInteger, index=True)
    cashier_person_id: Mapped[int | None] = mapped_column(
        ForeignKey("persons.id", ondelete="SET NULL")
    )
    entered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    left_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    links: Mapped[list[SessionLink]] = relationship(back_populates="session")


class SessionLink(TimestampMixin, Base):
    """Sessiyaga ko'rinish yoki shaxs bog'lanishi: usul va ishonch bilan. Tarix saqlanadi."""

    __tablename__ = "session_links"

    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("sessions.id", ondelete="CASCADE"), index=True
    )
    track_id: Mapped[int | None] = mapped_column(ForeignKey("tracks.id", ondelete="SET NULL"))
    person_id: Mapped[int | None] = mapped_column(ForeignKey("persons.id", ondelete="SET NULL"))
    camera_id: Mapped[str | None] = mapped_column(ForeignKey("cameras.id", ondelete="SET NULL"))
    methods: Mapped[list[str]] = mapped_column(JsonType)  # LinkMethod qiymatlari
    confidence: Mapped[float] = mapped_column(Float)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    candidates: Mapped[list[dict[str, Any]] | None] = mapped_column(JsonType)
    superseded_by_id: Mapped[int | None] = mapped_column(ForeignKey("session_links.id"))
    by_user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    evidence: Mapped[dict[str, Any] | None] = mapped_column(JsonType)  # rasm yo'llari va h.k.

    session: Mapped[PersonSession] = relationship(back_populates="links")


class Track(Base):
    """Bitta kamera ichidagi trek (ByteTrack)."""

    __tablename__ = "tracks"

    id: Mapped[int] = mapped_column(primary_key=True)
    camera_id: Mapped[str] = mapped_column(ForeignKey("cameras.id", ondelete="CASCADE"))
    local_id: Mapped[int] = mapped_column(Integer)
    session_id: Mapped[int | None] = mapped_column(
        ForeignKey("sessions.id", ondelete="SET NULL"), index=True
    )
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    summary: Mapped[dict[str, Any] | None] = mapped_column(JsonType)


# --- Hodisalar -------------------------------------------------------------


class Event(Base):
    __tablename__ = "events"

    id: Mapped[int] = mapped_column(primary_key=True)
    type: Mapped[EventType] = mapped_column(_enum(EventType, "event_type"), index=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    camera_id: Mapped[str | None] = mapped_column(ForeignKey("cameras.id", ondelete="SET NULL"))
    till: Mapped[int | None] = mapped_column(SmallInteger)
    session_id: Mapped[int | None] = mapped_column(
        ForeignKey("sessions.id", ondelete="SET NULL"), index=True
    )
    person_id: Mapped[int | None] = mapped_column(ForeignKey("persons.id", ondelete="SET NULL"))
    counterpart_session_id: Mapped[int | None] = mapped_column(
        ForeignKey("sessions.id", ondelete="SET NULL")
    )
    candidate_session_ids: Mapped[list[int] | None] = mapped_column(JsonType)
    owner_unknown: Mapped[bool] = mapped_column(Boolean, default=False)
    methods: Mapped[list[str] | None] = mapped_column(JsonType)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    severity: Mapped[int] = mapped_column(SmallInteger, default=1)  # 1 oddiy .. 3 yuqori
    status: Mapped[EventStatus] = mapped_column(
        _enum(EventStatus, "event_status"), default=EventStatus.confirmed
    )
    stage2_result: Mapped[dict[str, Any] | None] = mapped_column(JsonType)
    image_path: Mapped[str | None] = mapped_column(String(512))
    clip_path: Mapped[str | None] = mapped_column(String(512))
    floorplan_id: Mapped[int | None] = mapped_column(ForeignKey("floorplans.id"))
    data: Mapped[dict[str, Any] | None] = mapped_column(JsonType)
    silent: Mapped[bool] = mapped_column(Boolean, default=False)


class EventReview(TimestampMixin, Base):
    __tablename__ = "event_reviews"

    id: Mapped[int] = mapped_column(primary_key=True)
    event_id: Mapped[int] = mapped_column(ForeignKey("events.id", ondelete="CASCADE"), index=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    correct: Mapped[bool] = mapped_column(Boolean)
    corrected_type: Mapped[EventType | None] = mapped_column(_enum(EventType, "event_type"))
    moved_to_session_id: Mapped[int | None] = mapped_column(
        ForeignKey("sessions.id", ondelete="SET NULL")
    )
    comment: Mapped[str] = mapped_column(Text, default="")


# --- Kameralar, zonalar, chizma --------------------------------------------


class Camera(TimestampMixin, Base):
    __tablename__ = "cameras"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)  # masalan "cam-k1-cashier"
    name: Mapped[str] = mapped_column(String(128))
    role: Mapped[CameraRole] = mapped_column(_enum(CameraRole, "camera_role"))
    till: Mapped[int | None] = mapped_column(SmallInteger)
    host: Mapped[str | None] = mapped_column(String(255))
    channel: Mapped[int] = mapped_column(SmallInteger, default=1)
    port: Mapped[int] = mapped_column(Integer, default=554)
    rtsp_url: Mapped[str | None] = mapped_column(String(512))  # to'liq URL (parolsiz)
    rtsp_path_main: Mapped[str | None] = mapped_column(String(255))
    rtsp_path_sub: Mapped[str | None] = mapped_column(String(255))
    source_kind: Mapped[str] = mapped_column(String(16), default="rtsp")  # rtsp | file | webcam
    source_path: Mapped[str | None] = mapped_column(String(512))  # fayl yoki /dev/videoN
    username: Mapped[str | None] = mapped_column(String(64))  # bo'sh bo'lsa .env dan
    password_enc: Mapped[str | None] = mapped_column(String(512))  # bo'sh bo'lsa .env dan
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    record: Mapped[bool] = mapped_column(Boolean, default=True)
    description: Mapped[str] = mapped_column(Text, default="")
    info: Mapped[dict[str, Any] | None] = mapped_column(JsonType)  # ONVIF: model, kodek, fps


class Zone(TimestampMixin, Base):
    __tablename__ = "zones"

    id: Mapped[int] = mapped_column(primary_key=True)
    camera_id: Mapped[str] = mapped_column(ForeignKey("cameras.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(64))
    purpose: Mapped[str] = mapped_column(String(32))  # door, exit_line, desk, cashier_side, ...
    kind: Mapped[ZoneKind] = mapped_column(_enum(ZoneKind, "zone_kind"))
    points: Mapped[list[list[float]]] = mapped_column(JsonType)  # kadrga nisbiy [0..1]
    auto: Mapped[bool] = mapped_column(Boolean, default=False)  # chizmadan hosil bo'lgan
    floorplan_id: Mapped[int | None] = mapped_column(ForeignKey("floorplans.id"))


class Floorplan(TimestampMixin, Base):
    """Xona chizmasi. Har o'zgarish yangi versiya; eski hodisalar eski versiyaga bog'liq."""

    __tablename__ = "floorplans"
    __table_args__ = (UniqueConstraint("version"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    version: Mapped[int] = mapped_column(Integer)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False)
    data: Mapped[dict[str, Any]] = mapped_column(JsonType)
    comment: Mapped[str] = mapped_column(Text, default="")
    by_user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))


class Calibration(TimestampMixin, Base):
    __tablename__ = "calibrations"

    id: Mapped[int] = mapped_column(primary_key=True)
    camera_id: Mapped[str] = mapped_column(ForeignKey("cameras.id", ondelete="CASCADE"))
    floorplan_id: Mapped[int] = mapped_column(ForeignKey("floorplans.id", ondelete="CASCADE"))
    plane: Mapped[Plane] = mapped_column(_enum(Plane, "plane"))
    plane_height_m: Mapped[float] = mapped_column(Float, default=0.0)
    image_points: Mapped[list[list[float]]] = mapped_column(JsonType)  # piksel
    plan_points: Mapped[list[list[float]]] = mapped_column(JsonType)  # metr
    homography: Mapped[list[list[float]]] = mapped_column(JsonType)  # 3x3, rasm -> chizma
    error_m: Mapped[float] = mapped_column(Float)
    image_size: Mapped[list[int] | None] = mapped_column(JsonType)
    reference_image_path: Mapped[str | None] = mapped_column(String(512))


# --- Jadval, sozlamalar, audit, Telegram -----------------------------------


class Schedule(Base):
    """Hafta kuni bo'yicha ish vaqti (bir kunda bir nechta oraliq bo'lishi mumkin)."""

    __tablename__ = "schedules"

    id: Mapped[int] = mapped_column(primary_key=True)
    weekday: Mapped[int] = mapped_column(SmallInteger)  # 0=dushanba .. 6=yakshanba
    start: Mapped[time] = mapped_column(Time)
    end: Mapped[time] = mapped_column(Time)


class Holiday(Base):
    __tablename__ = "holidays"

    id: Mapped[int] = mapped_column(primary_key=True)
    day: Mapped[date] = mapped_column(Date, unique=True)
    name: Mapped[str] = mapped_column(String(128), default="")
    is_workday: Mapped[bool] = mapped_column(Boolean, default=False)  # ko'chirilgan ish kuni
    start: Mapped[time | None] = mapped_column(Time)
    end: Mapped[time | None] = mapped_column(Time)


class Setting(Base):
    __tablename__ = "settings"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[Any] = mapped_column(JsonType)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class AuditLog(Base):
    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    username: Mapped[str] = mapped_column(String(64), default="")
    action: Mapped[str] = mapped_column(String(64))
    entity: Mapped[str] = mapped_column(String(64), default="")
    entity_id: Mapped[str | None] = mapped_column(String(64))
    details: Mapped[dict[str, Any] | None] = mapped_column(JsonType)
    ip: Mapped[str | None] = mapped_column(String(64))


class TelegramMessage(TimestampMixin, Base):
    __tablename__ = "telegram_queue"

    id: Mapped[int] = mapped_column(primary_key=True)
    event_id: Mapped[int | None] = mapped_column(ForeignKey("events.id", ondelete="SET NULL"))
    chat_id: Mapped[str | None] = mapped_column(String(64))
    text: Mapped[str] = mapped_column(Text)
    image_path: Mapped[str | None] = mapped_column(String(512))
    status: Mapped[TelegramStatus] = mapped_column(
        _enum(TelegramStatus, "telegram_status"), default=TelegramStatus.queued, index=True
    )
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    next_try_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_error: Mapped[str | None] = mapped_column(Text)
    # sessiya zanjiri (app/notify/sessionfeed.py)
    session_id: Mapped[int | None] = mapped_column(
        ForeignKey("sessions.id", ondelete="SET NULL"), index=True
    )
    kind: Mapped[str | None] = mapped_column(String(16))  # open | event | close | video | ...
    media_type: Mapped[str | None] = mapped_column(String(16))  # render | video
    media_path: Mapped[str | None] = mapped_column(String(512))
    meta: Mapped[dict[str, Any] | None] = mapped_column(JsonType)
    reply_to_id: Mapped[int | None] = mapped_column(
        ForeignKey("telegram_queue.id", ondelete="SET NULL")
    )
    tg_message_id: Mapped[int | None] = mapped_column(BigInteger)


class TelegramChat(TimestampMixin, Base):
    """Bot qo'shilgan chat. Xabar faqat admin ruxsat bergan (`approved`) chatlarga ketadi."""

    __tablename__ = "telegram_chats"

    id: Mapped[int] = mapped_column(primary_key=True)
    chat_id: Mapped[int] = mapped_column(BigInteger, unique=True)
    bot_id: Mapped[int | None] = mapped_column(BigInteger)
    title: Mapped[str] = mapped_column(String(256), default="")
    kind: Mapped[str] = mapped_column(String(32), default="")  # private/group/supergroup/channel
    username: Mapped[str | None] = mapped_column(String(64))
    status: Mapped[TelegramChatStatus] = mapped_column(
        _enum(TelegramChatStatus, "telegram_chat_status"), default=TelegramChatStatus.pending
    )
    member_status: Mapped[str] = mapped_column(String(32), default="member")  # left/kicked/...
    event_types: Mapped[list[str]] = mapped_column(JsonType, default=list)
    send_images: Mapped[bool] = mapped_column(Boolean, default=True)
    added_by: Mapped[str] = mapped_column(String(128), default="")
    last_seen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    approved_by_user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL")
    )
    last_error: Mapped[str | None] = mapped_column(Text)


class StagedTake(TimestampMixin, Base):
    """Sahnalashtirilgan yozuv (T3.6): ssenariy, vaqt oralig'i va kesilgan kliplar."""

    __tablename__ = "staged_takes"

    id: Mapped[int] = mapped_column(primary_key=True)
    scenario: Mapped[str] = mapped_column(String(64), index=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    note: Mapped[str] = mapped_column(Text, default="")
    by_user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    clips: Mapped[dict[str, str] | None] = mapped_column(JsonType)  # kamera -> mp4 yo'li
    valid: Mapped[bool] = mapped_column(Boolean, default=True)  # xato olingan bo'lsa False


class LabelSample(TimestampMixin, Base):
    """O'qitish uchun rasm namunasi: qo'l kontaktida avtomatik olinadi, admin belgilaydi.

    `image_path` - admin ko'radigan rasm (qo'llar kontur bilan belgilangan), `data_path` - model
    kirishi (kontursiz kesmalar, `.npz`). Bo'linish (train/val/test) yaratilganda qotiriladi.
    """

    __tablename__ = "label_samples"

    id: Mapped[int] = mapped_column(primary_key=True)
    kind: Mapped[str] = mapped_column(String(32), default="hand", index=True)
    event_id: Mapped[int | None] = mapped_column(
        ForeignKey("events.id", ondelete="SET NULL"), index=True
    )
    camera_id: Mapped[str | None] = mapped_column(ForeignKey("cameras.id", ondelete="SET NULL"))
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    image_path: Mapped[str] = mapped_column(String(512))
    data_path: Mapped[str] = mapped_column(String(512))
    suggestion: Mapped[str | None] = mapped_column(String(32))
    suggestion_source: Mapped[str | None] = mapped_column(String(32))  # ssenariy | model
    suggestion_score: Mapped[float | None] = mapped_column(Float)
    label: Mapped[str | None] = mapped_column(String(32), index=True)
    labeled_by_user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL")
    )
    labeled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    split: Mapped[str] = mapped_column(String(8), default="train")
    meta: Mapped[dict[str, Any] | None] = mapped_column(JsonType)
