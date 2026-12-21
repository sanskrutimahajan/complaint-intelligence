"""Logins, sessions, roles and the access log (ADR 010).

* Passwords are stored only as argon2 hashes. Accounts are the demo users from config, created from
  environment variables; nobody can create an account through the API.
* A session is a short-lived signed token (JWT) AND a server-side record. Every request checks the
  record, so signing out ends the session at once, even though the token itself has not expired.
* Failed sign-ins are limited two ways: per client address (rate limit) and per account (lockout after
  repeated failures). Unknown usernames are counted and answered exactly like real ones, so the
  responses don't reveal which accounts exist.
* Every sign-in, sign-out, lockout and every allowed or denied request is written to ``access_log``.
"""
from __future__ import annotations

import functools
import hmac
import ipaddress
import logging
import secrets
import sqlite3
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

from complaint_intel.config import AUTH, DEMO_USERS, AuthConfig

log = logging.getLogger(__name__)

ROLES = ("analyst", "supervisor", "auditor")
INTAKE = "intake"  # the intake service: an API key, not a person

# Who may call what. The API enforces this; the dashboard only hides what a role can't use.
# Assignment isn't built yet, so every complaint is unassigned and analysts see the whole queue
# ("own assigned + unassigned" = all, for now; ADR 010).
PERMISSIONS: dict[str, set[str]] = {
    "route": {INTAKE},                               # POST /route: stores a complaint and a decision
    "route_preview": {"analyst", "supervisor"},      # POST /route/preview: what the model would do; stores nothing
    "queue": {"analyst", "supervisor"},              # GET /queue
    "review": {"analyst", "supervisor"},             # POST /review/{id}
    "audit": {"supervisor", "auditor"},              # GET /audit, CSV, /audit/{id}
    "stats": {"supervisor", "auditor"},              # GET /stats
    "corrections": {"supervisor", "auditor"},        # GET /audit/corrections
    "access_log": {"auditor"},                       # GET /access-log
    "reference": {"analyst", "supervisor", "auditor"},  # GET /products, /model, /channels
}

# How a refusal reads: "Auditors can't see the review queue."
ACTION_WORDS = {
    "route": "send complaints for routing; only the intake service can",
    "route_preview": "try the router",
    "queue": "see the review queue",
    "review": "review complaints",
    "audit": "see the audit log",
    "stats": "see desk statistics",
    "corrections": "see correction rates",
    "access_log": "see the access log",
    "reference": "see this",
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    username TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('analyst', 'supervisor', 'auditor')),
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    sid TEXT PRIMARY KEY,
    username TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    revoked_at TEXT
);
CREATE TABLE IF NOT EXISTS login_failures (
    username TEXT PRIMARY KEY,
    failures INTEGER NOT NULL DEFAULT 0,
    locked_until TEXT
);
CREATE TABLE IF NOT EXISTS access_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL,
    username TEXT,
    role TEXT,
    event TEXT NOT NULL,          -- login, login_failed, lockout, logout, request, view_text, retention
    endpoint TEXT,
    complaint_id TEXT,
    allowed INTEGER NOT NULL,
    detail TEXT,
    client TEXT
);
CREATE INDEX IF NOT EXISTS access_log_at ON access_log (at);
CREATE INDEX IF NOT EXISTS access_log_complaint ON access_log (complaint_id);
"""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(t: datetime) -> str:
    return t.isoformat(timespec="seconds")


@dataclass(frozen=True)
class User:
    username: str
    display_name: str
    role: str
    sid: str | None = None

    def public(self) -> dict:
        return {"username": self.username, "display_name": self.display_name, "role": self.role}


class LoginRefused(Exception):
    """A sign-in that failed; ``status`` and ``message`` are what the caller sees."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


def _serialized(method):
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapper


class RateLimiter:
    """At most ``attempts`` calls per ``seconds`` per key (a client address). In memory, per process."""

    def __init__(self, attempts: int, seconds: int, clock=time.monotonic):
        self.attempts, self.seconds, self.clock = attempts, seconds, clock
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = self.clock()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] >= self.seconds:
                hits.popleft()
            if len(hits) >= self.attempts:
                return False
            hits.append(now)
            return True


class AuthStore:
    """Users, sessions, sign-in failures and the access log, in the service's SQLite file."""

    def __init__(self, path: Path, cfg: AuthConfig = AUTH):
        self.cfg = cfg
        self._lock = threading.RLock()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False, timeout=10)
        self.conn.execute("PRAGMA secure_delete = ON")
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)
        self.conn.commit()
        self._hasher = PasswordHasher()
        self._dummy_hash = self._hasher.hash(secrets.token_urlsafe(16))  # same work for unknown users
        self.secret = cfg.secret or _ephemeral_secret()
        self.limiter = RateLimiter(cfg.rate_limit_attempts, cfg.rate_limit_seconds)

    # ---------------------------------------------------------------- accounts

    @_serialized
    def upsert_user(self, username: str, display_name: str, role: str, password: str) -> None:
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")
        if len(password) < 12:
            raise ValueError("passwords must be at least 12 characters")
        self.conn.execute(
            "INSERT INTO users (username, display_name, role, password_hash, created_at) VALUES (?,?,?,?,?) "
            "ON CONFLICT(username) DO UPDATE SET display_name=excluded.display_name, role=excluded.role, "
            "password_hash=excluded.password_hash",
            (username, display_name, role, self._hasher.hash(password), _iso(_now())))
        self.conn.commit()

    def ensure_demo_users(self, environ) -> list[str]:
        """Create or update each demo account whose DEMO_<ROLE>_PASSWORD is set. Returns the usernames."""
        made = []
        for username, info in DEMO_USERS.items():
            password = environ.get(f"DEMO_{username.upper()}_PASSWORD", "")
            if password:
                self.upsert_user(username, info["display_name"], info["role"], password)
                made.append(username)
        return made

    @_serialized
    def get_user(self, username: str) -> User | None:
        r = self.conn.execute("SELECT username, display_name, role FROM users WHERE username=?", (username,)).fetchone()
        return User(r["username"], r["display_name"], r["role"]) if r else None

    # ---------------------------------------------------------------- sign-in

    def authenticate(self, username: str, password: str, client: str) -> User:
        """Check a password, with rate limit and lockout. Raises ``LoginRefused``; logs every outcome."""
        username = username.strip().lower()
        if not self.limiter.allow(client):
            self.log("login_failed", username=username, allowed=False, detail="rate limited", client=client)
            raise LoginRefused(429, "Too many sign-in attempts from this address. Wait a few minutes and try again.")
        locked = self.locked_for(username)
        if locked:
            self.log("login_failed", username=username, allowed=False, detail="account locked", client=client)
            raise LoginRefused(423, f"This account is locked after repeated failed sign-ins. Try again in "
                                    f"{max(1, round(locked / 60))} minutes.")
        with self._lock:
            row = self.conn.execute("SELECT username, display_name, role, password_hash FROM users WHERE username=?",
                                    (username,)).fetchone()
        ok = self._verify(row["password_hash"] if row else self._dummy_hash, password) and row is not None
        if not ok:
            if self._record_failure(username):
                self.log("lockout", username=username, allowed=False,
                         detail=f"{self.cfg.max_failures} failed sign-ins in a row", client=client)
            self.log("login_failed", username=username, allowed=False, detail="wrong username or password", client=client)
            raise LoginRefused(401, "Wrong username or password.")
        self._reset_failures(username)
        user = User(row["username"], row["display_name"], row["role"])
        self.log("login", username=user.username, role=user.role, allowed=True, client=client)
        return user

    def _verify(self, password_hash: str, password: str) -> bool:
        try:
            return self._hasher.verify(password_hash, password)
        except (VerificationError, InvalidHashError):
            return False

    @_serialized
    def locked_for(self, username: str) -> float:
        """Seconds left on a lockout, or 0."""
        r = self.conn.execute("SELECT locked_until FROM login_failures WHERE username=?", (username,)).fetchone()
        if not r or not r["locked_until"]:
            return 0.0
        return max(0.0, (datetime.fromisoformat(r["locked_until"]) - _now()).total_seconds())

    @_serialized
    def _record_failure(self, username: str) -> bool:
        """Count a failure; lock the account when the count reaches the limit. True if it just locked."""
        self.conn.execute("INSERT INTO login_failures (username, failures) VALUES (?, 1) ON CONFLICT(username) "
                          "DO UPDATE SET failures = failures + 1", (username,))
        failures = self.conn.execute("SELECT failures FROM login_failures WHERE username=?", (username,)).fetchone()[0]
        locked = failures >= self.cfg.max_failures
        if locked:
            until = _now() + timedelta(minutes=self.cfg.lockout_minutes)
            self.conn.execute("UPDATE login_failures SET failures=0, locked_until=? WHERE username=?",
                              (_iso(until), username))
        self.conn.commit()
        return locked

    @_serialized
    def _reset_failures(self, username: str) -> None:
        self.conn.execute("DELETE FROM login_failures WHERE username=?", (username,))
        self.conn.commit()

    # ---------------------------------------------------------------- sessions

    @_serialized
    def start_session(self, user: User) -> dict:
        sid = secrets.token_urlsafe(24)
        now = _now()
        expires = now + timedelta(minutes=self.cfg.session_minutes)
        self.conn.execute("INSERT INTO sessions (sid, username, created_at, expires_at) VALUES (?,?,?,?)",
                          (sid, user.username, _iso(now), _iso(expires)))
        self.conn.commit()
        token = jwt.encode({"sub": user.username, "role": user.role, "sid": sid, "iat": int(now.timestamp()),
                            "exp": int(expires.timestamp()), "iss": "complaint-intel"}, self.secret, algorithm="HS256")
        return {"access_token": token, "token_type": "bearer", "expires_in": self.cfg.session_minutes * 60,
                "user": user.public()}

    def user_from_token(self, token: str) -> User | None:
        """The signed-in user, or None if the token is bad or expired or its session has ended."""
        try:
            claims = jwt.decode(token, self.secret, algorithms=["HS256"], issuer="complaint-intel",
                                options={"require": ["exp", "sub", "sid"]})
        except jwt.PyJWTError:
            return None
        with self._lock:
            row = self.conn.execute(
                "SELECT s.expires_at, s.revoked_at, u.username, u.display_name, u.role FROM sessions s "
                "JOIN users u ON u.username = s.username WHERE s.sid=? AND s.username=?",
                (claims["sid"], claims["sub"])).fetchone()
        if not row or row["revoked_at"] or datetime.fromisoformat(row["expires_at"]) <= _now():
            return None
        return User(row["username"], row["display_name"], row["role"], claims["sid"])

    @_serialized
    def end_session(self, sid: str) -> None:
        self.conn.execute("UPDATE sessions SET revoked_at=? WHERE sid=? AND revoked_at IS NULL", (_iso(_now()), sid))
        self.conn.commit()

    # ---------------------------------------------------------------- intake key

    def intake_key_ok(self, key: str | None) -> bool:
        expected = self.cfg.intake_api_key
        return bool(expected and key) and hmac.compare_digest(key.encode(), expected.encode())

    # ---------------------------------------------------------------- access log

    @_serialized
    def log(self, event: str, *, allowed: bool, username: str | None = None, role: str | None = None,
            endpoint: str | None = None, complaint_id: str | None = None, detail: str | None = None,
            client: str | None = None) -> None:
        self.conn.execute(
            "INSERT INTO access_log (at, username, role, event, endpoint, complaint_id, allowed, detail, client) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (_iso(_now()), username, role, event, endpoint, complaint_id, int(allowed), detail, client))
        self.conn.commit()

    @_serialized
    def log_many(self, rows: list[dict]) -> None:
        """Several entries in one transaction (e.g. each complaint shown on one queue page)."""
        at = _iso(_now())
        self.conn.executemany(
            "INSERT INTO access_log (at, username, role, event, endpoint, complaint_id, allowed, detail, client) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            [(at, r.get("username"), r.get("role"), r["event"], r.get("endpoint"), r.get("complaint_id"),
              int(r["allowed"]), r.get("detail"), r.get("client")) for r in rows])
        self.conn.commit()

    @_serialized
    def access_log(self, limit: int = 50, offset: int = 0, username: str | None = None, event: str | None = None,
                   allowed: bool | None = None, complaint_id: str | None = None) -> dict:
        clauses, params = [], []
        for col, val in (("username", username), ("event", event), ("complaint_id", complaint_id)):
            if val:
                clauses.append(f"{col} = ?")
                params.append(val)
        if allowed is not None:
            clauses.append("allowed = ?")
            params.append(int(allowed))
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        total = self.conn.execute(f"SELECT COUNT(*) FROM access_log {where}", params).fetchone()[0]
        rows = self.conn.execute(f"SELECT * FROM access_log {where} ORDER BY id DESC LIMIT ? OFFSET ?",
                                 (*params, limit, offset)).fetchall()
        items = [{**dict(r), "allowed": bool(r["allowed"])} for r in rows]
        return {"items": items, "total": total, "limit": limit, "offset": offset}


def client_address(peer: str | None, forwarded_for: str | None, trusted: str = AUTH.trusted_proxies) -> str:
    """The caller's address. X-Forwarded-For is believed only from a trusted proxy (the dashboard server)."""
    peer = peer or "unknown"
    if forwarded_for:
        try:
            ip = ipaddress.ip_address(peer)
            if any(ip in ipaddress.ip_network(n.strip(), strict=False) for n in trusted.split(",") if n.strip()):
                return forwarded_for.split(",")[0].strip()
        except ValueError:
            pass
    return peer


@functools.lru_cache(maxsize=1)
def _ephemeral_secret() -> str:
    log.warning("AUTH_SECRET is not set: using a random secret, so sessions end when the service restarts.")
    return secrets.token_urlsafe(48)
