import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(os.getenv("USAGE_DB_PATH", "/data/usage.db"))
MONTHLY_LIMIT_MINUTES = float(os.getenv("MONTHLY_LIMIT_MINUTES", "900.0"))
WARN_THRESHOLD_MINUTES = float(os.getenv("WARN_THRESHOLD_MINUTES", "200.0"))


def _current_month() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


@contextmanager
def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=30.0, check_same_thread=False)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS monthly_usage (
                month TEXT PRIMARY KEY,
                minutes REAL NOT NULL DEFAULT 0.0
            )
            """
        )
        conn.commit()
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _ensure_month(conn: sqlite3.Connection, month: str) -> float:
    row = conn.execute(
        "SELECT minutes FROM monthly_usage WHERE month = ?", (month,)
    ).fetchone()
    if row is None:
        conn.execute(
            "INSERT INTO monthly_usage (month, minutes) VALUES (?, 0.0)", (month,)
        )
        return 0.0
    return float(row[0])


def _format_usage(month: str, used: float) -> dict:
    remaining = max(0.0, MONTHLY_LIMIT_MINUTES - used)
    return {
        "month": month,
        "used_minutes": round(used, 1),
        "remaining_minutes": round(remaining, 1),
        "limit_minutes": MONTHLY_LIMIT_MINUTES,
        "low_minutes_warning": remaining < WARN_THRESHOLD_MINUTES,
    }


def add_minutes(minutes: float) -> dict:
    month = _current_month()
    with _connect() as conn:
        current = _ensure_month(conn, month)
        new_total = current + float(minutes) if minutes > 0 else current
        if minutes > 0:
            conn.execute(
                "UPDATE monthly_usage SET minutes = ? WHERE month = ?",
                (new_total, month),
            )
        return _format_usage(month, new_total)


def get_usage() -> dict:
    month = _current_month()
    with _connect() as conn:
        used = _ensure_month(conn, month)
        return _format_usage(month, used)
