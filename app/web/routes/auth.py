"""Kirish, chiqish va joriy foydalanuvchi."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, HTTPException, Request, Response, status
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.config import get_settings
from app.storage.audit import audit
from app.storage.models import User
from app.web.deps import CurrentUser, Db, Store, client_ip
from app.web.security import (
    CSRF_COOKIE,
    SESSION_COOKIE,
    burn_time,
    get_limiter,
    hash_password,
    verify_password,
)

public = APIRouter(prefix="/api/auth", tags=["auth"])
router = APIRouter(prefix="/api/auth", tags=["auth"])


class LoginIn(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class MeOut(BaseModel):
    id: int
    username: str
    full_name: str
    role: str
    must_change_password: bool
    csrf: str


def _me(user: User, csrf: str) -> MeOut:
    return MeOut(
        id=user.id,
        username=user.username,
        full_name=user.full_name,
        role=user.role.value,
        must_change_password=user.must_change_password,
        csrf=csrf,
    )


def _set_cookies(resp: Response, token: str, csrf: str) -> None:
    s = get_settings()
    max_age = s.session_ttl_hours * 3600
    resp.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=max_age,
        httponly=True,
        samesite="strict",
        secure=s.cookie_secure,
        path="/",
    )
    # CSRF token JS uchun o'qiladigan cookie'da ham (ikki marta yuborish usuli)
    resp.set_cookie(
        CSRF_COOKIE, csrf, max_age=max_age, samesite="strict", secure=s.cookie_secure, path="/"
    )


@public.post("/login", response_model=MeOut)
def login(body: LoginIn, request: Request, response: Response, db: Db, store: Store) -> MeOut:
    ip = client_ip(request)
    limiter = get_limiter()
    wait = limiter.blocked_for(body.username, ip)
    if wait:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            f"Ko'p noto'g'ri urinish. {wait // 60 + 1} daqiqadan keyin qayta urinib ko'ring",
        )
    user = db.scalar(select(User).where(User.username == body.username))
    if user is None:
        burn_time(body.password)
    if user is None or not user.is_active or not verify_password(user.password_hash, body.password):
        limiter.fail(body.username, ip)
        audit(db, None, "login_failed", "user", details={"username": body.username}, ip=ip)
        db.commit()
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Login yoki parol noto'g'ri")
    limiter.reset(body.username)
    sess = store.create(user.id, user.role.value)
    user.last_login_at = datetime.now(UTC)
    audit(db, user, "login", "user", user.id, ip=ip)
    db.commit()
    _set_cookies(response, sess.token, sess.csrf)
    return _me(user, sess.csrf)


@public.post("/logout", status_code=204)
def logout(request: Request, response: Response, store: Store) -> Response:
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        store.delete(token)
    response.status_code = 204
    response.delete_cookie(SESSION_COOKIE, path="/")
    response.delete_cookie(CSRF_COOKIE, path="/")
    return response


@router.get("/me", response_model=MeOut)
def me(p: CurrentUser) -> MeOut:
    return _me(p.user, p.session.csrf)


class PasswordIn(BaseModel):
    current_password: str
    new_password: str = Field(min_length=8, max_length=256)


@router.post("/password", status_code=204)
def change_password(body: PasswordIn, p: CurrentUser, db: Db, store: Store) -> None:
    """O'z parolini o'zgartirish (faqat admin; kuzatuvchi paroli admin tomonidan tiklanadi)."""
    user = db.get(User, p.user.id)
    assert user is not None
    if not verify_password(user.password_hash, body.current_password):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Joriy parol noto'g'ri")
    user.password_hash = hash_password(body.new_password)
    user.must_change_password = False
    audit(db, user, "password_change", "user", user.id)
    db.commit()
    store.revoke_user(user.id, except_token=p.session.token)
