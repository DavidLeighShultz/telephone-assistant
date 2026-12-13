from datetime import datetime, timezone
from typing import Dict

_MONTHLY_MINUTES: Dict[str, float] = {}


def _month_key() -> str:
    now = datetime.now(timezone.utc)
    return f"{now.year:04d}-{now.month:02d}"


def add_minutes(minutes: float) -> float:
    """Record call minutes for the current UTC month and return the updated total."""
    key = _month_key()
    current = _MONTHLY_MINUTES.get(key, 0.0) + float(minutes)
    _MONTHLY_MINUTES[key] = current
    return current


def get_usage() -> Dict[str, float]:
    """Return current month usage and remaining minutes against the 1,000-minute cap."""
    key = _month_key()
    used = _MONTHLY_MINUTES.get(key, 0.0)
    limit = 1000.0
    return {
        "month": key,
        "minutes_used": used,
        "minutes_limit": limit,
        "minutes_remaining": max(0.0, limit - used),
    }
