"""SQLite database connection, schema migrations, and dev user seeding."""
from __future__ import annotations

import hashlib
import os
import secrets
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from backend.app.core.config import get_settings

MIGRATIONS_DIR = Path(__file__).resolve().parent.parent.parent / "migrations"


@contextmanager
def get_db(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    target = db_path or get_settings().database_path
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    cols = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def init_db(db_path: Path | None = None) -> None:
    migration_files = sorted(MIGRATIONS_DIR.glob("*.sql"))
    settings = get_settings()
    with get_db(db_path) as conn:
        for mig in migration_files:
            conn.executescript(mig.read_text(encoding="utf-8"))

        # Non-destructive ownership columns for existing tables
        _ensure_column(conn, "uploaded_images", "owner_id", "TEXT")
        _ensure_column(conn, "uploaded_images", "project_id", "TEXT")
        _ensure_column(conn, "damage_detections", "owner_id", "TEXT")
        _ensure_column(conn, "saved_masks", "owner_id", "TEXT")
        _ensure_column(conn, "edge_detections", "owner_id", "TEXT")

        # Seed demo Admin account ONLY in development mode (never expose demo creds in production)
        if settings.app_env == "development":
            has_user = conn.execute("SELECT 1 FROM users LIMIT 1").fetchone()
            if not has_user:
                demo_user = os.getenv("DEMO_ADMIN_USERNAME", "restorer")
                demo_pass = os.getenv("DEMO_ADMIN_PASSWORD", "restorer123")
                salt = secrets.token_hex(16)
                pw_hash = hashlib.pbkdf2_hmac(
                    "sha256", demo_pass.encode("utf-8"), bytes.fromhex(salt), 180000
                ).hex()
                conn.execute(
                    "INSERT INTO users(id, username, salt, password_hash, role, created_at) VALUES(?,?,?,?,?,?)",
                    (str(uuid.uuid4()), demo_user, salt, pw_hash, "Admin", datetime.now(timezone.utc).isoformat()),
                )
