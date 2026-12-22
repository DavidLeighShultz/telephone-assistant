from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

DB_PATH = os.getenv("USAGE_DB_PATH", "/data/usage_tracker.db")
MONTHLY_LIMIT_MINUTES = int(os.getenv("MONTHLY_LIMIT_MINUTES", "1000"))
WARNING_THRESHOLD_MINUTES = int(os.getenv("WARNING_THRESHOLD_MINUTES", "800"))
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8080"))

app = FastAPI(title="Telephone Assistant Tools")


class LogCallRequest(BaseModel):
    duration_minutes: float
    call_id: Optional[str] = None
    month_key: Optional[str] = None


def _current_month_key() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


def _ensure_schema_and_backfill(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS monthly_usage (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            month_key TEXT NOT NULL,
            minutes_used REAL NOT NULL DEFAULT 0,
            call_count INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL
        )
        """
    )
    cols = [row[1] for row in cur.execute("PRAGMA table_info(monthly_usage)").fetchall()]
    if "month_key" not in cols:
        cur.execute("ALTER TABLE monthly_usage ADD COLUMN month_key TEXT")
    if "minutes_used" not in cols:
        cur.execute("ALTER TABLE monthly_usage ADD COLUMN minutes_used REAL NOT NULL DEFAULT 0")
    if "call_count" not in cols:
        cur.execute("ALTER TABLE monthly_usage ADD COLUMN call_count INTEGER NOT NULL DEFAULT 0")
    if "updated_at" not in cols:
        cur.execute("ALTER TABLE monthly_usage ADD COLUMN updated_at TEXT")

    default_month = _current_month_key()
    now_iso = datetime.now(timezone.utc).isoformat()
    cur.execute(
        """
        UPDATE monthly_usage
        SET month_key = ?
        WHERE month_key IS NULL OR TRIM(month_key) = ''
        """,
        (default_month,),
    )
    cur.execute(
        """
        UPDATE monthly_usage
        SET updated_at = ?
        WHERE updated_at IS NULL OR TRIM(updated_at) = ''
        """,
        (now_iso,),
    )
    cur.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_monthly_usage_month_key
        ON monthly_usage (month_key)
        """
    )
    conn.commit()


def _get_connection() -> sqlite3.Connection:
    parent = os.path.dirname(DB_PATH)
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    _ensure_schema_and_backfill(conn)
    return conn


@app.on_event("startup")
def on_startup() -> None:
    conn = _get_connection()
    conn.close()


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "db_path": DB_PATH, "month_key": _current_month_key()}


@app.post("/tools/log_call")
def log_call(payload: LogCallRequest) -> dict[str, Any]:
    if payload.duration_minutes < 0:
        raise HTTPException(status_code=400, detail="duration_minutes must be non-negative")

    month_key = (payload.month_key or _current_month_key()).strip()
    now_iso = datetime.now(timezone.utc).isoformat()

    try:
        conn = _get_connection()
        cur = conn.cursor()

        row = cur.execute(
            "SELECT id, minutes_used, call_count FROM monthly_usage WHERE month_key = ? ORDER BY id ASC LIMIT 1",
            (month_key,),
        ).fetchone()

        if row is None:
            cur.execute(
                """
                INSERT INTO monthly_usage (month_key, minutes_used, call_count, updated_at)
                VALUES (?, ?, 1, ?)
                """,
                (month_key, float(payload.duration_minutes), now_iso),
            )
            new_minutes = float(payload.duration_minutes)
            new_calls = 1
        else:
            new_minutes = float(row["minutes_used"]) + float(payload.duration_minutes)
            new_calls = int(row["call_count"]) + 1
            cur.execute(
                """
                UPDATE monthly_usage
                SET minutes_used = ?, call_count = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_minutes, new_calls, now_iso, row["id"]),
            )

        conn.commit()
        conn.close()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to log call: {exc}") from exc

    remaining = max(0.0, MONTHLY_LIMIT_MINUTES - new_minutes)
    warning = new_minutes >= WARNING_THRESHOLD_MINUTES
    limit_reached = new_minutes >= MONTHLY_LIMIT_MINUTES

    return {
        "status": "ok",
        "month_key": month_key,
        "call_id": payload.call_id,
        "minutes_used": round(new_minutes, 2),
        "call_count": new_calls,
        "monthly_limit_minutes": MONTHLY_LIMIT_MINUTES,
        "remaining_minutes": round(remaining, 2),
        "warning": warning,
        "limit_reached": limit_reached,
    }


@app.get("/tools/usage")
def get_usage(month_key: Optional[str] = None) -> dict[str, Any]:
    target_month = (month_key or _current_month_key()).strip()
    try:
        conn = _get_connection()
        row = conn.execute(
            "SELECT minutes_used, call_count, updated_at FROM monthly_usage WHERE month_key = ? ORDER BY id ASC LIMIT 1",
            (target_month,),
        ).fetchone()
        conn.close()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read usage: {exc}") from exc

    minutes_used = float(row["minutes_used"]) if row else 0.0
    call_count = int(row["call_count"]) if row else 0
    updated_at = row["updated_at"] if row else None

    return {
        "month_key": target_month,
        "minutes_used": round(minutes_used, 2),
        "call_count": call_count,
        "monthly_limit_minutes": MONTHLY_LIMIT_MINUTES,
        "remaining_minutes": round(max(0.0, MONTHLY_LIMIT_MINUTES - minutes_used), 2),
        "warning": minutes_used >= WARNING_THRESHOLD_MINUTES,
        "limit_reached": minutes_used >= MONTHLY_LIMIT_MINUTES,
        "updated_at": updated_at,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("tool_server:app", host=HOST, port=PORT, log_level="info")
