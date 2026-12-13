import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(os.getenv("USAGE_DB_PATH", "/data/usage.db"))
MONTHLY_LIMIT_MINUTES = float(os.getenv("MONTHLY_LIMIT_MINUTES", "900.0"))
WARN_THRESHOLD_MINUTES = float(os.getenv("WARN_THRESHOLD_MINUTES", "200.0"))


def _current_month() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS monthly_usage (
            month TEXT PRIMARY KEY,
            minutes REAL NOT NULL DEFAULT 0.0
        )
        """
    )
    conn.commit()
    return conn


def _ensure_month(conn: sqlite3.Connection, month: str) -> float:
    row = conn.execute(
        "SELECT minutes FROM monthly_usage WHERE month = ?", (month,)
    ).fetchone()
    if row is None:
        conn.execute(
            "INSERT INTO monthly_usage (month, minutes) VALUES (?, 0.0)", (month,)
        )
        conn.commit()
        return 0.0
    return float(row[0])


def add_minutes(minutes: float) -> dict:
    if minutes <= 0:
        return get_usage()
    month = _current_month()
    with _connect() as conn:
        current = _ensure_month(conn, month)
        new_total = current + float(minutes)
        conn.execute(
            "UPDATE monthly_usage SET minutes = ? WHERE month = ?",
            (new_total, month),
        )
        conn.commit()
    return get_usage()


def get_usage() -> dict:
    month = _current_month()
    with _connect() as conn:
        used = _ensure_month(conn, month)
        remaining = max(0.0, MONTHLY_LIMIT_MINUTES - used)
        return {
            "month": month,
            "used_minutes": round(used, 1),
            "remaining_minutes": round(remaining, 1),
            "limit_minutes": MONTHLY_LIMIT_MINUTES,
            "low_minutes_warning": remaining < WARN_THRESHOLD_MINUTES,
        }
