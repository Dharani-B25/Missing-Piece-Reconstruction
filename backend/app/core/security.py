"""Security helpers: safe storage paths, PBKDF2 password hashing, and HS256 JWT auth."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from pathlib import Path
from typing import Optional

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.app.core.config import get_settings
from backend.app.database.db import get_db

bearer_scheme = HTTPBearer(auto_error=False)


def safe_storage_path(base_dir: Path, filename: str) -> Path:
    """Resolve a filename inside base_dir while blocking path traversal."""
    candidate = (base_dir / Path(filename).name).resolve()
    base_resolved = base_dir.resolve()
    if base_resolved not in candidate.parents and candidate != base_resolved:
        raise ValueError("Invalid storage path")
    return candidate


def hash_password(password: str, salt_hex: Optional[str] = None) -> tuple[str, str]:
    salt = salt_hex or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), 180000).hex()
    return salt, digest


def verify_password(password: str, salt_hex: str, expected_hash: str) -> bool:
    _, candidate = hash_password(password, salt_hex=salt_hex)
    return hmac.compare_digest(candidate, expected_hash)


def sign_jwt(payload: dict, secret: str, ttl_seconds: int = 86400) -> str:
    def _b64(raw: bytes) -> bytes:
        return base64.urlsafe_b64encode(raw).rstrip(b"=")

    header = _b64(b'{"alg":"HS256","typ":"JWT"}')
    body_dict = {**payload, "exp": int(time.time()) + ttl_seconds}
    body = _b64(json.dumps(body_dict, separators=(",", ":")).encode("utf-8"))
    signing_input = header + b"." + body
    sig = _b64(hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest())
    return (signing_input + b"." + sig).decode("ascii")


def verify_jwt(token: str, secret: str) -> dict:
    try:
        header, body, sig = token.encode("ascii").split(b".")
        signing_input = header + b"." + body
        expected = base64.urlsafe_b64encode(
            hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
        ).rstrip(b"=")
        if not hmac.compare_digest(sig, expected):
            raise ValueError("Invalid token signature")
        padded = body + b"=" * (-len(body) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded))
        if int(payload.get("exp", 0)) < int(time.time()):
            raise ValueError("Expired token")
        return payload
    except Exception as exc:
        raise HTTPException(status_code=401, detail="Invalid or expired session") from exc


def get_current_user(creds: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme)) -> dict:
    if not creds or not creds.credentials:
        raise HTTPException(status_code=401, detail="Authentication required")
    settings = get_settings()
    payload = verify_jwt(creds.credentials, settings.secret_key)
    with get_db(settings.database_path) as conn:
        user = conn.execute(
            "SELECT id, username, role, created_at FROM users WHERE id = ?",
            (payload.get("sub"),),
        ).fetchone()
    if not user:
        raise HTTPException(status_code=401, detail="Session user not found")
    return dict(user)


def get_optional_user(creds: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme)) -> Optional[dict]:
    settings = get_settings()
    if not creds or not creds.credentials:
        if settings.enforce_auth:
            raise HTTPException(status_code=401, detail="Authentication required")
        return None
    return get_current_user(creds)


def require_admin(user: dict = Depends(get_current_user)) -> dict:
    if user.get("role") != "Admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    return user
