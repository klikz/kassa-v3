"""Parol xeshi, Redis'dagi login sessiyalari, CSRF va urinishlarni cheklash."""

from __future__ import annotations

import json
import secrets
import time
from dataclasses import asdict, dataclass
from functools import lru_cache

import redis
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

from app.config import get_settings

SESSION_COOKIE = "kassa3_session"
CSRF_COOKIE = "kassa3_csrf"
CSRF_HEADER = "X-CSRF-Token"

PREFIX = "kassa3:"
PRESENCE_KEY = f"{PREFIX}presence"  # login token -> {user_id, ip, agent, at}
ONLINE_S = 90  # shundan yaqinda so'rov yuborgan sessiya "ulangan" (panel 30 s da bir so'raydi)
TOUCH_EVERY_S = 15.0
MAX_FAILS = 5  # shuncha noto'g'ri urinishdan keyin bloklanadi
FAIL_WINDOW_S = 15 * 60

_hasher = PasswordHasher()


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    try:
        return _hasher.verify(password_hash, password)
    except (VerificationError, InvalidHashError):
        return False


# Mavjud bo'lmagan foydalanuvchi uchun ham bir xil vaqt ketishi uchun
_DUMMY_HASH = hash_password("dummy-password-for-timing")


def burn_time(password: str) -> None:
    verify_password(_DUMMY_HASH, password)


@lru_cache
def get_redis() -> redis.Redis:
    return redis.Redis.from_url(get_settings().redis_url, decode_responses=True)


@lru_cache
def get_redis_bytes() -> redis.Redis:
    """Ikkilik qiymatlar (JPEG kadrlar) uchun: javob matnga o'girilmaydi."""
    return redis.Redis.from_url(get_settings().redis_url, decode_responses=False)


@dataclass
class LoginSession:
    token: str
    user_id: int
    role: str
    csrf: str
    created_at: float


class SessionStore:
    def __init__(self, r: redis.Redis, ttl_s: int) -> None:
        self.r = r
        self.ttl = ttl_s

    def _key(self, token: str) -> str:
        return f"{PREFIX}sess:{token}"

    def _user_key(self, user_id: int) -> str:
        return f"{PREFIX}user_sess:{user_id}"

    def create(self, user_id: int, role: str) -> LoginSession:
        s = LoginSession(
            token=secrets.token_urlsafe(32),
            user_id=user_id,
            role=role,
            csrf=secrets.token_urlsafe(24),
            created_at=time.time(),
        )
        pipe = self.r.pipeline()
        pipe.set(self._key(s.token), json.dumps(asdict(s)), ex=self.ttl)
        pipe.sadd(self._user_key(user_id), s.token)
        pipe.expire(self._user_key(user_id), self.ttl)
        pipe.execute()
        return s

    def get(self, token: str | None) -> LoginSession | None:
        if not token:
            return None
        raw = self.r.get(self._key(token))
        if not raw:
            return None
        # Sirpanuvchi muddat: faol foydalanuvchi chiqarib yuborilmaydi
        self.r.expire(self._key(token), self.ttl)
        return LoginSession(**json.loads(raw))

    def delete(self, token: str) -> None:
        raw = self.r.get(self._key(token))
        self.r.delete(self._key(token))
        self.r.hdel(PRESENCE_KEY, token)
        if raw:
            self.r.srem(self._user_key(json.loads(raw)["user_id"]), token)

    def revoke_user(self, user_id: int, except_token: str | None = None) -> int:
        """Foydalanuvchining barcha sessiyalarini darhol bekor qiladi."""
        tokens = self.r.smembers(self._user_key(user_id))
        n = 0
        for t in tokens:
            if t == except_token:
                continue
            self.r.delete(self._key(t))
            self.r.srem(self._user_key(user_id), t)
            self.r.hdel(PRESENCE_KEY, t)
            n += 1
        return n

    # --- kim ulangan --------------------------------------------------------------
    _touched: dict[str, tuple[float, str]] = {}  # jarayon ichida: token -> (yozilgan vaqt, ip)

    def touch(self, s: LoginSession, ip: str, agent: str, now: float | None = None) -> None:
        """Sessiyaning oxirgi so'rovi: qaysi kompyuterdan (IP) va brauzerdan. Redis'ga har so'rovda
        emas, `TOUCH_EVERY_S` da bir (yoki IP o'zgarsa) yoziladi."""
        now = time.time() if now is None else now
        last = self._touched.get(s.token)
        if last is not None and now - last[0] < TOUCH_EVERY_S and last[1] == ip:
            return
        self._touched[s.token] = (now, ip)
        if len(self._touched) > 1000:
            self._touched.clear()
        row = {"user_id": s.user_id, "ip": ip, "agent": agent[:300], "at": now,
               "since": s.created_at}  # fmt: skip
        self.r.hset(PRESENCE_KEY, s.token, json.dumps(row))

    def presence(self) -> list[tuple[str, dict]]:
        """Amaldagi sessiyalarning oxirgi so'rovlari; tugagan sessiyalar o'chiriladi."""
        rows = self.r.hgetall(PRESENCE_KEY)
        if not rows:
            return []
        tokens = list(rows)
        pipe = self.r.pipeline()
        for t in tokens:
            pipe.exists(self._key(t))
        flags = pipe.execute()
        out, dead = [], []
        for t, ok in zip(tokens, flags, strict=True):
            if ok:
                out.append((t, json.loads(rows[t])))
            else:
                dead.append(t)
        if dead:
            self.r.hdel(PRESENCE_KEY, *dead)
        return out


def get_session_store() -> SessionStore:
    return SessionStore(get_redis(), get_settings().session_ttl_hours * 3600)


class LoginLimiter:
    """Login va IP bo'yicha noto'g'ri urinishlarni sanaydi."""

    def __init__(self, r: redis.Redis) -> None:
        self.r = r

    def _keys(self, username: str, ip: str) -> list[str]:
        return [f"{PREFIX}loginfail:u:{username.lower()}", f"{PREFIX}loginfail:ip:{ip}"]

    def blocked_for(self, username: str, ip: str) -> int:
        """Bloklangan bo'lsa qolgan soniyalar, aks holda 0."""
        worst = 0
        for k in self._keys(username, ip):
            n = int(self.r.get(k) or 0)
            limit = MAX_FAILS if ":u:" in k else MAX_FAILS * 4
            if n >= limit:
                worst = max(worst, int(self.r.ttl(k)))
        return max(worst, 0)

    def fail(self, username: str, ip: str) -> None:
        pipe = self.r.pipeline()
        for k in self._keys(username, ip):
            pipe.incr(k)
            pipe.expire(k, FAIL_WINDOW_S, nx=True)
        pipe.execute()

    def reset(self, username: str) -> None:
        self.r.delete(self._keys(username, "")[0])


def get_limiter() -> LoginLimiter:
    return LoginLimiter(get_redis())
