"""Foydalanuvchilarni boshqarish (faqat admin)."""

from __future__ import annotations

import hashlib
import re
import time
from datetime import UTC, datetime

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.storage.audit import audit
from app.storage.models import User, UserRole
from app.web.deps import AdminUser, CurrentUser, Db, Store
from app.web.security import ONLINE_S, hash_password

router = APIRouter(prefix="/api/users", tags=["users"])

USERNAME_RE = r"^[a-zA-Z0-9_.-]{3,64}$"


class UserOut(BaseModel):
    id: int
    username: str
    full_name: str
    role: UserRole
    is_active: bool
    must_change_password: bool
    last_login_at: datetime | None
    created_at: datetime

    model_config = {"from_attributes": True}


class UserCreate(BaseModel):
    username: str = Field(pattern=USERNAME_RE)
    full_name: str = Field(default="", max_length=128)
    password: str = Field(min_length=8, max_length=256)
    role: UserRole


class UserUpdate(BaseModel):
    full_name: str | None = Field(default=None, max_length=128)
    role: UserRole | None = None
    is_active: bool | None = None


class PasswordReset(BaseModel):
    password: str = Field(min_length=8, max_length=256)


def _get(db: Session, user_id: int) -> User:
    u = db.get(User, user_id)
    if u is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Foydalanuvchi topilmadi")
    return u


def _active_admins(db: Session) -> int:
    return db.scalar(
        select(func.count()).where(User.role == UserRole.admin, User.is_active.is_(True))
    )


@router.get("", response_model=list[UserOut])
def list_users(_: CurrentUser, db: Db) -> list[User]:
    return list(db.scalars(select(User).order_by(User.id)))


class ConnectionOut(BaseModel):
    """Panelga kirgan bitta brauzer (kompyuter yoki telefon)."""

    id: str  # login tokenidan olingan qisqa belgi (tokenning o'zi berilmaydi)
    user_id: int
    username: str
    full_name: str
    role: UserRole
    ip: str
    device: str  # "Chrome, Windows"
    agent: str
    last_seen_at: datetime
    login_at: datetime
    online: bool  # oxirgi `ONLINE_S` ichida so'rov yuborgan
    current: bool  # so'rov yuborayotgan sessiyaning o'zi


_BROWSERS = (("Edg/", "Edge"), ("YaBrowser", "Yandex"), ("OPR/", "Opera"), ("Firefox/", "Firefox"),
             ("Chrome/", "Chrome"), ("Safari/", "Safari"))  # fmt: skip
_SYSTEMS = (("Android", "Android"), ("iPhone", "iPhone"), ("iPad", "iPad"),
            ("Windows", "Windows"), ("Mac OS X", "macOS"), ("Linux", "Linux"))  # fmt: skip


def device_label(agent: str) -> str:
    """Brauzer va tizim nomi (User-Agent dan, taxminiy)."""
    browser = next((name for key, name in _BROWSERS if key in agent), "")
    system = next((name for key, name in _SYSTEMS if key in agent), "")
    if not browser and agent:
        browser = re.split(r"[/ ]", agent, maxsplit=1)[0][:30]
    return ", ".join(x for x in (browser, system) if x) or "noma'lum"


@router.get("/connections", response_model=list[ConnectionOut])
def connections(p: CurrentUser, db: Db, store: Store) -> list[ConnectionOut]:
    """Panelga kirib turgan brauzerlar: qaysi foydalanuvchi, qaysi IP dan, oxirgi faollik."""
    rows = store.presence()
    users = {u.id: u for u in db.scalars(select(User).where(
        User.id.in_({r["user_id"] for _t, r in rows})))}  # fmt: skip
    now = time.time()
    out = []
    for token, r in rows:
        u = users.get(r["user_id"])
        if u is None:
            continue
        agent = r.get("agent") or ""
        out.append(ConnectionOut(
            id=hashlib.sha256(token.encode()).hexdigest()[:12], user_id=u.id,
            username=u.username, full_name=u.full_name, role=u.role, ip=r.get("ip") or "",
            device=device_label(agent), agent=agent,
            last_seen_at=datetime.fromtimestamp(r["at"], UTC),
            login_at=datetime.fromtimestamp(r.get("since") or r["at"], UTC),
            online=now - r["at"] <= ONLINE_S, current=token == p.session.token,
        ))  # fmt: skip
    return sorted(out, key=lambda c: (not c.online, -c.last_seen_at.timestamp()))


@router.get("/{user_id}", response_model=UserOut)
def get_user(user_id: int, _: CurrentUser, db: Db) -> User:
    return _get(db, user_id)


@router.post("", response_model=UserOut, status_code=201)
def create_user(body: UserCreate, p: AdminUser, db: Db) -> User:
    if db.scalar(select(User).where(func.lower(User.username) == body.username.lower())):
        raise HTTPException(status.HTTP_409_CONFLICT, "Bu login band")
    u = User(
        username=body.username,
        full_name=body.full_name,
        password_hash=hash_password(body.password),
        role=body.role,
        must_change_password=False,
    )
    db.add(u)
    db.flush()
    audit(db, p.user, "user_create", "user", u.id, {"username": u.username, "role": u.role})
    db.commit()
    return u


@router.patch("/{user_id}", response_model=UserOut)
def update_user(user_id: int, body: UserUpdate, p: AdminUser, db: Db, store: Store) -> User:
    u = _get(db, user_id)
    changes: dict[str, object] = {}
    demote = body.role is not None and body.role != UserRole.admin and u.role == UserRole.admin
    disable = body.is_active is False and u.is_active
    if (demote or disable) and u.role == UserRole.admin and u.is_active and _active_admins(db) <= 1:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "Oxirgi faol adminni o'chirib yoki rolini tushirib bo'lmaydi"
        )
    for field in ("full_name", "role", "is_active"):
        val = getattr(body, field)
        if val is not None and val != getattr(u, field):
            changes[field] = val
            setattr(u, field, val)
    if changes:
        audit(db, p.user, "user_update", "user", u.id, changes)
        db.commit()
        if "role" in changes or changes.get("is_active") is False:
            store.revoke_user(u.id)
    return u


@router.post("/{user_id}/password", status_code=204)
def reset_password(user_id: int, body: PasswordReset, p: AdminUser, db: Db, store: Store) -> None:
    u = _get(db, user_id)
    u.password_hash = hash_password(body.password)
    u.must_change_password = u.id != p.user.id
    audit(db, p.user, "user_password_reset", "user", u.id)
    db.commit()
    store.revoke_user(u.id, except_token=p.session.token if u.id == p.user.id else None)
