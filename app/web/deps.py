"""Umumiy dependency'lar: joriy foydalanuvchi, CSRF va rollar.

Qoida (T1.7): himoyalangan routerdagi har bir endpoint `api_guard` orqali o'tadi.
- kirmagan foydalanuvchi: 401;
- o'zgartiruvchi so'rov (GET/HEAD/OPTIONS dan boshqa) CSRF tokensiz: 403;
- o'zgartiruvchi so'rov `kuzatuvchi` rolidan: 403.
Login va chiqish alohida ochiq routerda. Yangi endpoint himoyalangan routerga qo'shilsa,
avtomatik himoyalanadi.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, HTTPException, Request, WebSocket, status
from sqlalchemy.orm import Session

from app.storage.db import get_db
from app.storage.models import User, UserRole
from app.web.security import (
    CSRF_HEADER,
    SESSION_COOKIE,
    LoginSession,
    SessionStore,
    get_session_store,
)

SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}

Db = Annotated[Session, Depends(get_db)]
Store = Annotated[SessionStore, Depends(get_session_store)]


@dataclass
class Principal:
    user: User
    session: LoginSession

    @property
    def is_admin(self) -> bool:
        return self.user.role == UserRole.admin


def _load(db: Session, store: SessionStore, token: str | None) -> Principal | None:
    sess = store.get(token)
    if sess is None:
        return None
    user = db.get(User, sess.user_id)
    if user is None or not user.is_active or user.role.value != sess.role:
        # O'chirilgan yoki roli o'zgargan: sessiya darhol yaroqsiz
        store.delete(sess.token)
        return None
    return Principal(user, sess)


def api_guard(request: Request, db: Db, store: Store) -> Principal:
    p = _load(db, store, request.cookies.get(SESSION_COOKIE))
    if p is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Tizimga kirilmagan")
    if request.method not in SAFE_METHODS:
        header = request.headers.get(CSRF_HEADER, "")
        if not secrets.compare_digest(header, p.session.csrf):
            raise HTTPException(status.HTTP_403_FORBIDDEN, "CSRF token noto'g'ri")
        if not p.is_admin:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Kuzatuvchi o'zgartira olmaydi")
    request.state.principal = p
    store.touch(p.session, client_ip(request), request.headers.get("user-agent", ""))
    return p


def require_admin(p: Annotated[Principal, Depends(api_guard)]) -> Principal:
    """Faqat admin chaqiradigan endpointlar (kuzatuvchi o'qiydiganlari `CurrentUser` oladi)."""
    if not p.is_admin:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Faqat admin uchun")
    return p


CurrentUser = Annotated[Principal, Depends(api_guard)]
AdminUser = Annotated[Principal, Depends(require_admin)]


def websocket_principal(ws: WebSocket, db: Session, store: SessionStore) -> Principal | None:
    """WebSocket ham faqat kirgan foydalanuvchiga (cookie orqali)."""
    return _load(db, store, ws.cookies.get(SESSION_COOKIE))


def client_ip(request: Request) -> str:
    return request.client.host if request.client else ""
