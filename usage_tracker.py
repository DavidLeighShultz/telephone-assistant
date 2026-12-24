"""Monthly usage tracker for Telephone Assistant Tools (SQLite)."""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, Optional

DEFAULT_DB_PATH = "/data/usage.db"
DEFAULT_MONTHLY_LIMIT_MINUTES = 1000.0
WARN_THRESHOLD_RATIO = 0.80
CRITICAL_THRESHOLD_RATIO = 0.90


class UsageTracker:
    """Tracks monthly SIP/agent minute usage keyed by UTC calendar month (YYYY-MM)."""

    def __init__(
        self,
        db_path: Optional[str] = None,
        monthly_limit_minutes: Optional[float] = None,
    ) -> None:
        self.db_path = db_path or os.getenv("USAGE_DB_PATH", DEFAULT_DB_PATH)
        env_limit = os.getenv("LIVEKIT_MONTHLY_LIMIT_MINUTES")
        if monthly_limit_minutes is not None:
            self.monthly_limit_minutes = float(monthly_limit_minutes)
        elif env_limit:
            self.monthly_limit_minutes = float(env_limit)
        else:
            self.monthly_limit_minutes = DEFAULT_MONTHLY_LIMIT_MINUTES

        parent_dir = os.path.dirname(self.db_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            table_exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'monthly_usage'"
            ).fetchone()

            if table_exists:
                columns = {
                    row["name"]
                    for row in conn.execute("PRAGMA table_info(monthly_usage)").fetchall()
                }
                if "month_key" not in columns:
                    conn.execute("DROP TABLE monthly_usage")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS monthly_usage (
                    month_key TEXT PRIMARY KEY,
                    used_minutes REAL NOT NULL DEFAULT 0.0,
                    call_count INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    @staticmethod
    def current_month_key(now: Optional[datetime] = None) -> str:
        dt = now or datetime.now(timezone.utc)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        return dt.strftime("%Y-%m")

    @staticmethod
    def next_reset_utc(now: Optional[datetime] = None) -> str:
        dt = now or datetime.now(timezone.utc)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        if dt.month == 12:
            next_dt = dt.replace(
                year=dt.year + 1, month=1, day=1, hour=0, minute=0, second=0, microsecond=0
            )
        else:
            next_dt = dt.replace(
                month=dt.month + 1, day=1, hour=0, minute=0, second=0, microsecond=0
            )
        return next_dt.isoformat()

    def log_call(self, minutes: float, now: Optional[datetime] = None) -> Dict[str, Any]:
        if minutes < 0:
            raise ValueError("minutes must be non-negative")
        month_key = self.current_month_key(now)
        updated_at = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO monthly_usage (month_key, used_minutes, call_count, updated_at)
                VALUES (?, ?, 1, ?)
                ON CONFLICT(month_key) DO UPDATE SET
                    used_minutes = monthly_usage.used_minutes + excluded.used_minutes,
                    call_count = monthly_usage.call_count + 1,
                    updated_at = excluded.updated_at
                """,
                (month_key, float(minutes), updated_at),
            )
            conn.commit()

        return self.get_usage(now=now)

    def get_usage(self, now: Optional[datetime] = None) -> Dict[str, Any]:
        month_key = self.current_month_key(now)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT used_minutes, call_count, updated_at FROM monthly_usage WHERE month_key = ?",
                (month_key,),
            ).fetchone()

        used_minutes = float(row["used_minutes"]) if row else 0.0
        call_count = int(row["call_count"]) if row else 0
        updated_at = row["updated_at"] if row else None

        limit_minutes = self.monthly_limit_minutes
        remaining_minutes = max(0.0, limit_minutes - used_minutes)
        utilization_pct = (used_minutes / limit_minutes * 100.0) if limit_minutes > 0 else 0.0
        ratio = (used_minutes / limit_minutes) if limit_minutes > 0 else 0.0

        warning_level = "none"
        warning_message: Optional[str] = None
        if ratio >= 1.0:
            warning_level = "exceeded"
            warning_message = (
                f"Usage limit reached ({used_minutes:.1f}/{limit_minutes:.0f} minutes). "
                f"Resets on {self.next_reset_utc(now)}."
            )
        elif ratio >= CRITICAL_THRESHOLD_RATIO:
            warning_level = "critical"
            warning_message = (
                f"Approaching limit: {remaining_minutes:.1f} minutes left of "
                f"{limit_minutes:.0f} ({utilization_pct:.1f}% used). Resets {self.next_reset_utc(now)}."
            )
        elif ratio >= WARN_THRESHOLD_RATIO:
            warning_level = "warning"
            warning_message = (
                f"Heads up: {remaining_minutes:.1f} minutes left of "
                f"{limit_minutes:.0f} ({utilization_pct:.1f}% used). Resets {self.next_reset_utc(now)}."
            )

        return {
            "month": month_key,
            "reset_cycle": "calendar_month_utc_1st",
            "next_reset_utc": self.next_reset_utc(now),
            "used_minutes": round(used_minutes, 2),
            "remaining_minutes": round(remaining_minutes, 2),
            "monthly_limit_minutes": limit_minutes,
            "utilization_pct": round(utilization_pct, 2),
            "call_count": call_count,
            "updated_at": updated_at,
            "warning_level": warning_level,
            "warning": warning_message,
            "mid_call_warning_supported": False,
        }


_DEFAULT_TRACKER: Optional[UsageTracker] = None


def _get_tracker() -> UsageTracker:
    global _DEFAULT_TRACKER
    if _DEFAULT_TRACKER is None:
        _DEFAULT_TRACKER = UsageTracker()
    return _DEFAULT_TRACKER


def add_minutes(minutes: float, now: Optional[datetime] = None) -> Dict[str, Any]:
    """Module-level helper expected by tool_server.py to log call minutes."""
    return _get_tracker().log_call(minutes=minutes, now=now)


def get_usage(now: Optional[datetime] = None) -> Dict[str, Any]:
    """Module-level helper expected by tool_server.py to fetch current usage."""
    return _get_tracker().get_usage(now=now)


def log_call(minutes: float, now: Optional[datetime] = None) -> Dict[str, Any]:
    """Alias for add_minutes / UsageTracker.log_call."""
    return add_minutes(minutes=minutes, now=now)
