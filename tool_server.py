import asyncio
import json
import math
import os
import re
import time
import xml.etree.ElementTree as ET
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from html import unescape
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote_plus
from zoneinfo import ZoneInfo

import httpx
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from usage_tracker import add_minutes as tracker_add_minutes, get_usage as tracker_get_usage

DEFAULT_TZ_NAME = os.getenv("DEFAULT_TIMEZONE", "America/Los_Angeles")
DEFAULT_TZ = ZoneInfo(DEFAULT_TZ_NAME)
TOOL_API_KEY = os.getenv("TOOL_API_KEY", "").strip()
USAGE_FILE = os.getenv("USAGE_FILE", "/tmp/voice_usage.json")

FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY", "").strip()
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()
EXA_API_KEY = os.getenv("EXA_API_KEY", "").strip()
SERPER_API_KEY = os.getenv("SERPER_API_KEY", "").strip()
FIRECRAWL_API_KEY = os.getenv("FIRECRAWL_API_KEY", "").strip()
SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY", "").strip()
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "").strip()
API_SPORTS_KEY = os.getenv("API_SPORTS_KEY", "").strip()
TMDB_API_KEY = os.getenv("TMDB_API_KEY", "").strip()
OMDB_API_KEY = os.getenv("OMDB_API_KEY", "").strip()

USER_AGENT = "ZeroCostVoiceAssistant/2.4 (contact@example.com)"
BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}
TIMEOUT_SEC = 2.8
ARTICLE_TIMEOUT_SEC = 4.0

_http_client: Optional[httpx.AsyncClient] = None
_SPORTS_CACHE: Dict[str, Tuple[float, str]] = {}
_SPORTS_CACHE_TTL_SEC = 90.0
_SPORTS_STALE_TTL_SEC = 43200.0

SPORTS_RSS_FEEDS = [
    ("ESPN Top Headlines", "https://www.espn.com/espn/rss/news"),
    ("CBS Sports Headlines", "https://www.cbssports.com/rss/headlines/"),
    ("Yahoo Sports", "https://sports.yahoo.com/rss/"),
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _http_client
    _http_client = httpx.AsyncClient(
        timeout=TIMEOUT_SEC,
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT},
        limits=httpx.Limits(max_keepalive_connections=20, max_connections=40),
    )
    try:
        yield
    finally:
        if _http_client is not None:
            await _http_client.aclose()
            _http_client = None


app = FastAPI(title="Multi-Tool Voice Server", lifespan=lifespan)


def _get_client() -> Tuple[httpx.AsyncClient, bool]:
    if _http_client is not None and not _http_client.is_closed:
        return _http_client, False
    return (
        httpx.AsyncClient(
            timeout=TIMEOUT_SEC,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT},
        ),
        True,
    )


def _verify_api_key(x_api_key: Optional[str]) -> None:
    if TOOL_API_KEY and (x_api_key or "").strip() != TOOL_API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")


class QueryRequest(BaseModel):
    query: str = ""
    url: Optional[str] = None
    league: Optional[str] = None
    category: Optional[str] = None
    lean: Optional[str] = None
    location: Optional[str] = None
    origin: Optional[str] = None
    destination: Optional[str] = None
    base: Optional[str] = None
    quote: Optional[str] = None
    country_code: Optional[str] = None
    year: Optional[int] = None
    value: Optional[float] = None
    from_unit: Optional[str] = None
    to_unit: Optional[str] = None
    min_magnitude: Optional[float] = None
    days: Optional[int] = None
    tz_name: Optional[str] = None


class QuoteRequest(BaseModel):
    symbol: str = ""


class LogCallRequest(BaseModel):
    minutes: float = 0.0


class EmailReadRequest(BaseModel):
    max_results: int = 5
    query: str = "is:unread"


class EmailSendRequest(BaseModel):
    to: str = ""
    subject: str = ""
    body: str = ""


class EmailTrashRequest(BaseModel):
    message_id: str = ""


class SmsSendRequest(BaseModel):
    phone: str = ""
    message: str = ""


class SmsReadRequest(BaseModel):
    max_results: int = 5


def _now_local(tz_name: Optional[str] = None) -> datetime:
    tz = ZoneInfo(tz_name) if tz_name else DEFAULT_TZ
    return datetime.now(tz)


def _format_ts(ts_ms_or_sec: Optional[float], tz_name: Optional[str] = None) -> str:
    if ts_ms_or_sec is None:
        return "unknown time"
    sec = ts_ms_or_sec / 1000.0 if ts_ms_or_sec > 1e11 else ts_ms_or_sec
    tz = ZoneInfo(tz_name) if tz_name else DEFAULT_TZ
    dt = datetime.fromtimestamp(sec, tz=timezone.utc).astimezone(tz)
    return dt.strftime("%Y-%m-%d %I:%M %p %Z")


def _load_usage() -> Dict[str, Any]:
    default = {"total_calls": 0, "total_minutes": 0.0, "last_call_at": None}
    try:
        if os.path.exists(USAGE_FILE):
            with open(USAGE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return {
                        "total_calls": int(data.get("total_calls", 0)),
                        "total_minutes": float(data.get("total_minutes", 0.0)),
                        "last_call_at": data.get("last_call_at"),
                    }
    except Exception:
        pass
    return default


def _save_usage(data: Dict[str, Any]) -> None:
    try:
        parent = os.path.dirname(USAGE_FILE)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(USAGE_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f)
    except Exception:
        pass


@app.post("/tools/log_call")
async def log_call(
    req: LogCallRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    mins = max(0.0, float(req.minutes or 0.0))
    tracker_usage = tracker_add_minutes(mins)
    usage = _load_usage()
    usage["total_calls"] = int(usage["total_calls"]) + 1
    usage["total_minutes"] = tracker_usage["used_minutes"]
    usage["last_call_at"] = _now_local().isoformat()
    _save_usage(usage)
    return {
        "status": "logged",
        "minutes": round(mins, 2),
        "usage": {**usage, **tracker_usage},
        "result": (
            f"Logged {mins:.2f} min. Used {tracker_usage['used_minutes']} of "
            f"{tracker_usage['limit_minutes']} min ({tracker_usage['remaining_minutes']} remaining)."
        ),
    }


@app.post("/tools/get_usage")
async def get_usage(x_api_key: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    tracker_usage = tracker_get_usage()
    usage = _load_usage()
    msg = (
        f"For {tracker_usage['month']}, you have used {tracker_usage['used_minutes']} minutes "
        f"with {tracker_usage['remaining_minutes']} minutes remaining "
        f"(limit: {tracker_usage['limit_minutes']} minutes, total calls logged: {usage['total_calls']})."
    )
    return {"usage": {**usage, **tracker_usage}, "result": msg}


@app.get("/health")
async def health() -> Dict[str, Any]:
    return {"status": "ok", "default_timezone": DEFAULT_TZ_NAME}


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
