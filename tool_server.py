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

import base64
from email.message import EmailMessage

import httpx
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

import sqlite3 as _sqlite3
from usage_tracker import add_minutes as _raw_tracker_add_minutes, get_usage as _raw_tracker_get_usage

_FALLBACK_USAGE_DB = os.getenv("FALLBACK_USAGE_DB_PATH", "/tmp/usage_tracker_fallback.db")


def _ensure_fallback_month_key() -> None:
    parent = os.path.dirname(_FALLBACK_USAGE_DB)
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = _sqlite3.connect(_FALLBACK_USAGE_DB, timeout=10)
    try:
        conn.execute(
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
        conn.commit()
    finally:
        conn.close()


def tracker_add_minutes(minutes: float) -> Dict[str, Any]:
    try:
        return _raw_tracker_add_minutes(minutes)
    except Exception as exc:
        print(f"[usage_tracker] fallback after error: {exc}", flush=True)
        _ensure_fallback_month_key()
        month_key = datetime.now(timezone.utc).strftime("%Y-%m")
        now_iso = datetime.now(timezone.utc).isoformat()
        conn = _sqlite3.connect(_FALLBACK_USAGE_DB, timeout=10)
        try:
            row = conn.execute(
                "SELECT id, minutes_used, call_count FROM monthly_usage WHERE month_key = ? LIMIT 1",
                (month_key,),
            ).fetchone()
            if row is None:
                used = float(minutes)
                calls = 1
                conn.execute(
                    "INSERT INTO monthly_usage (month_key, minutes_used, call_count, updated_at) VALUES (?, ?, 1, ?)",
                    (month_key, used, now_iso),
                )
            else:
                used = float(row[1]) + float(minutes)
                calls = int(row[2]) + 1
                conn.execute(
                    "UPDATE monthly_usage SET minutes_used = ?, call_count = ?, updated_at = ? WHERE id = ?",
                    (used, calls, now_iso, row[0]),
                )
            conn.commit()
            return {"month": month_key, "used_minutes": used, "call_count": calls, "limit_minutes": 1000.0}
        finally:
            conn.close()


def tracker_get_usage() -> Dict[str, Any]:
    try:
        return _raw_tracker_get_usage()
    except Exception as exc:
        print(f"[usage_tracker] get_usage fallback after error: {exc}", flush=True)
        _ensure_fallback_month_key()
        month_key = datetime.now(timezone.utc).strftime("%Y-%m")
        conn = _sqlite3.connect(_FALLBACK_USAGE_DB, timeout=10)
        try:
            row = conn.execute(
                "SELECT minutes_used, call_count FROM monthly_usage WHERE month_key = ? LIMIT 1",
                (month_key,),
            ).fetchone()
            used = float(row[0]) if row else 0.0
            calls = int(row[1]) if row else 0
            return {"month": month_key, "used_minutes": used, "call_count": calls, "limit_minutes": 1000.0}
        finally:
            conn.close()

DEFAULT_TZ_NAME = os.getenv("DEFAULT_TIMEZONE", "America/Los_Angeles")
DEFAULT_TZ = ZoneInfo(DEFAULT_TZ_NAME)
TOOL_API_KEY = os.getenv("TOOL_API_KEY", "").strip()
TEXTBELT_API_KEY = os.getenv("TEXTBELT_API_KEY", "").strip()
USAGE_FILE = os.getenv("USAGE_FILE", "/tmp/voice_usage.json")

FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY", "").strip()
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()
EXA_API_KEY = os.getenv("EXA_API_KEY", "").strip()
SERPER_API_KEY = os.getenv("SERPER_API_KEY", "").strip()
FIRECRAWL_API_KEY = os.getenv("FIRECRAWL_API_KEY", "").strip()
SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY", "").strip()
ENABLE_SERPAPI_FALLBACK = os.getenv("ENABLE_SERPAPI_FALLBACK", "false").strip().lower() in ("1", "true", "yes", "on")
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
FALLBACK_SEARCH_TIMEOUT_SEC = 1.8
FEED_TIMEOUT_SEC = 2.0

FAST_ROUTE_TIMEOUT_SEC = 4.2
RESEARCH_ROUTE_TIMEOUT_SEC = 6.5
USAGE_ROUTE_TIMEOUT_SEC = 4.0


async def _run_with_budget(coro, budget_sec: float, label: str, fallback_payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        return await asyncio.wait_for(coro, timeout=budget_sec)
    except asyncio.TimeoutError:
        print(f"[{label}] timeout_budget_exceeded budget={budget_sec}s", flush=True)
        return dict(fallback_payload)

_http_client: Optional[httpx.AsyncClient] = None

# Bounded TTL caches (guarded for 256MB machine constraints)
_SPORTS_CACHE: Dict[str, Tuple[float, str]] = {}
_SPORTS_CACHE_TTL_SEC = 90.0
_SPORTS_STALE_TTL_SEC = 43200.0  # 12-hour stale-cache safety net
_SPORTS_CACHE_MAX = 256

_GEO_CACHE: Dict[str, Tuple[float, Tuple[float, float, str]]] = {}
_GEO_CACHE_TTL_SEC = 21600.0  # 6 hours
_GEO_CACHE_MAX = 512

_ESPN_TEAMS_CACHE: Dict[Tuple[str, str], Tuple[float, List[Dict[str, Any]]]] = {}
_ESPN_TEAMS_TTL_SEC = 86400.0  # 24 hours

_RSS_CACHE: Dict[str, Tuple[float, str, List[Dict[str, str]]]] = {}
_RSS_CACHE_TTL_SEC = 90.0
_RSS_CACHE_MAX = 128

_SEARCH_CACHE: Dict[Tuple[str, int], Tuple[float, List[Dict[str, str]]]] = {}
_SEARCH_CACHE_TTL_SEC = 300.0  # 10-minute TTL to prevent duplicate quota drain
_SEARCH_CACHE_MAX = 128

_QUOTE_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_QUOTE_CACHE_TTL_SEC = 45.0  # short TTL to absorb bursty get_quote retries
_QUOTE_CACHE_MAX = 128

SPORTS_RSS_FEEDS = [
    ("ESPN Top Headlines", "https://www.espn.com/espn/rss/news"),
    ("CBS Sports Headlines", "https://www.cbssports.com/rss/headlines/"),
    ("Yahoo Sports", "https://sports.yahoo.com/rss/"),
]


def _ttl_cache_set(cache: Dict[Any, Any], key: Any, value: Any, max_entries: int) -> None:
    if key not in cache and len(cache) >= max_entries:
        oldest_key = next(iter(cache))
        cache.pop(oldest_key, None)
    cache[key] = value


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



# --- Gmail API (httpx + GMAIL_TOKEN_JSON auto-refresh) ---
GMAIL_TOKEN_JSON_RAW = os.getenv("GMAIL_TOKEN_JSON", "").strip()
_gmail_token_cache: Dict[str, Any] = {}
_gmail_token_lock = asyncio.Lock()


def _parse_gmail_token_json() -> Dict[str, Any]:
    if not GMAIL_TOKEN_JSON_RAW:
        return {}
    try:
        data = json.loads(GMAIL_TOKEN_JSON_RAW)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


async def _get_gmail_access_token(force_refresh: bool = False) -> Tuple[Optional[str], Optional[str]]:
    async with _gmail_token_lock:
        if not _gmail_token_cache:
            parsed = _parse_gmail_token_json()
            if not parsed:
                return None, "GMAIL_TOKEN_JSON is missing or not valid JSON."
            _gmail_token_cache.update(parsed)

        token = (_gmail_token_cache.get("token") or "").strip()
        refresh_token = (_gmail_token_cache.get("refresh_token") or "").strip()
        client_id = (_gmail_token_cache.get("client_id") or "").strip()
        client_secret = (_gmail_token_cache.get("client_secret") or "").strip()
        token_uri = (_gmail_token_cache.get("token_uri") or "https://oauth2.googleapis.com/token").strip()

        if token and not force_refresh:
            return token, None

        if not (refresh_token and client_id and client_secret):
            return None, "GMAIL_TOKEN_JSON is missing refresh_token, client_id, or client_secret."

        client, owns = _get_client()
        try:
            resp = await client.post(
                token_uri,
                data={
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "refresh_token": refresh_token,
                    "grant_type": "refresh_token",
                },
                timeout=10.0,
            )
            if resp.status_code != 200:
                return None, f"Gmail token refresh failed ({resp.status_code}): {resp.text[:200]}"
            payload = resp.json()
            new_token = (payload.get("access_token") or "").strip()
            if not new_token:
                return None, "Gmail token refresh returned no access_token."
            _gmail_token_cache["token"] = new_token
            return new_token, None
        except Exception as exc:
            return None, f"Gmail token refresh error: {exc}"
        finally:
            if owns:
                await client.aclose()


async def _gmail_request(
    method: str,
    path: str,
    params: Optional[Dict[str, Any]] = None,
    json_body: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    token, err = await _get_gmail_access_token(force_refresh=False)
    if err or not token:
        return None, err or "Unable to obtain Gmail access token."

    url = f"https://gmail.googleapis.com/gmail/v1/users/me{path}"
    for attempt in range(2):
        headers = {"Authorization": f"Bearer {token}"}
        client, owns = _get_client()
        try:
            resp = await client.request(
                method, url, params=params, json=json_body, headers=headers, timeout=10.0
            )
            if resp.status_code == 401 and attempt == 0:
                token, err = await _get_gmail_access_token(force_refresh=True)
                if err or not token:
                    return None, err or "Gmail token refresh failed after 401."
                continue
            if resp.status_code >= 400:
                return None, f"Gmail API error ({resp.status_code}): {resp.text[:240]}"
            if not resp.text.strip():
                return {}, None
            return resp.json(), None
        except Exception as exc:
            return None, f"Gmail request error: {exc}"
        finally:
            if owns:
                await client.aclose()
    return None, "Gmail request failed after retry."


def _extract_header(headers: List[Dict[str, str]], name: str) -> str:
    target = name.lower()
    for h in headers or []:
        if (h.get("name") or "").lower() == target:
            return h.get("value") or ""
    return ""


def _decode_b64url(data: str) -> str:
    if not data:
        return ""
    padded = data + "=" * (-len(data) % 4)
    try:
        return base64.urlsafe_b64decode(padded.encode("utf-8")).decode("utf-8", errors="replace")
    except Exception:
        return ""


def _extract_message_body(payload: Dict[str, Any]) -> str:
    if not payload:
        return ""
    mime = (payload.get("mimeType") or "").lower()
    body_data = ((payload.get("body") or {}).get("data") or "")
    if body_data and mime in ("text/plain", "text/html", ""):
        text = _decode_b64url(body_data)
        return _clean_html(text) if "html" in mime else text.strip()

    parts = payload.get("parts") or []
    plain_parts: List[str] = []
    html_parts: List[str] = []
    for part in parts:
        pmime = (part.get("mimeType") or "").lower()
        pdata = ((part.get("body") or {}).get("data") or "")
        if pdata:
            decoded = _decode_b64url(pdata)
            if "text/plain" in pmime:
                plain_parts.append(decoded.strip())
            elif "text/html" in pmime:
                html_parts.append(_clean_html(decoded))
        nested = _extract_message_body(part)
        if nested:
            plain_parts.append(nested)
    if plain_parts:
        return "\n".join(plain_parts).strip()
    if html_parts:
        return "\n".join(html_parts).strip()
    return ""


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
    symbols: Optional[List[str]] = None


class LogCallRequest(BaseModel):
    minutes: Optional[float] = None
    duration_minutes: Optional[float] = None
    call_id: Optional[str] = None
    month_key: Optional[str] = None


class EmailReadRequest(BaseModel):
    max_results: int = 5
    query: str = "is:unread"
    label: Optional[str] = None


class EmailSendRequest(BaseModel):
    to: str = ""
    subject: str = ""
    body: str = ""


class EmailTrashRequest(BaseModel):
    message_id: str = ""
    message_ids: List[str] = []
    query: str = ""
    max_results: int = 10



class EmailReadFullRequest(BaseModel):
    message_id: str


class EmailReplyRequest(BaseModel):
    to: str
    subject: str
    body: str
    thread_id: Optional[str] = None
    confirmed: bool = False


class EmailEmptyFolderRequest(BaseModel):
    confirmed: bool = False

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


def _normalize_tracker_usage(raw_usage: Any) -> Dict[str, Any]:
    data = raw_usage if isinstance(raw_usage, dict) else {}
    month = data.get("month") or _now_local().strftime("%Y-%m")
    used_minutes = float(data.get("used_minutes", data.get("total_minutes", 0.0)) or 0.0)
    limit_minutes = float(data.get("limit_minutes", data.get("monthly_limit_minutes", 0.0)) or 0.0)
    remaining_minutes = data.get("remaining_minutes")
    if remaining_minutes is None:
        remaining_minutes = max(0.0, limit_minutes - used_minutes) if limit_minutes else 0.0
    else:
        remaining_minutes = float(remaining_minutes)
    return {
        **data,
        "month": month,
        "used_minutes": round(used_minutes, 2),
        "limit_minutes": round(limit_minutes, 2),
        "remaining_minutes": round(remaining_minutes, 2),
    }


async def _get_json(
    url: str,
    params: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = TIMEOUT_SEC,
) -> Optional[Any]:
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)
    client, owns = _get_client()
    try:
        resp = await client.get(url, params=params, headers=req_headers, timeout=timeout)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        return None
    finally:
        if owns:
            await client.aclose()
    return None


async def _post_json(
    url: str,
    payload: Dict[str, Any],
    headers: Optional[Dict[str, str]] = None,
    timeout: float = TIMEOUT_SEC,
) -> Optional[Any]:
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)
    client, owns = _get_client()
    try:
        resp = await client.post(url, json=payload, headers=req_headers, timeout=timeout)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        return None
    finally:
        if owns:
            await client.aclose()
    return None


async def _get_text(
    url: str,
    params: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = TIMEOUT_SEC,
) -> Optional[str]:
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)
    client, owns = _get_client()
    try:
        resp = await client.get(url, params=params, headers=req_headers, timeout=timeout)
        if resp.status_code == 200:
            return resp.text
    except Exception:
        return None
    finally:
        if owns:
            await client.aclose()
    return None


def _clean_html(text: str) -> str:
    cleaned = re.sub(r"<(script|style|noscript)[^>]*>.*?</\1>", " ", text or "", flags=re.S | re.I)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = unescape(cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _extract_article_text(html: str, max_chars: int = 3500) -> str:
    if not html:
        return ""
    body = re.sub(
        r"<(script|style|noscript|nav|header|footer|aside)[^>]*>.*?</\1>",
        " ",
        html,
        flags=re.S | re.I,
    )
    chunks: List[str] = []
    for match in re.finditer(r"<(h[1-4]|li|tr|p)[^>]*>(.*?)</\1>", body, flags=re.S | re.I):
        tag = match.group(1).lower()
        txt = _clean_html(match.group(2))
        if not txt:
            continue
        if tag.startswith("h") and len(txt) >= 4:
            chunks.append(f"\n## {txt}")
        elif tag == "li" and len(txt) >= 8:
            chunks.append(f"- {txt}")
        elif tag == "tr" and len(txt) >= 10:
            chunks.append(f"- {txt}")
        elif tag == "p" and len(txt) >= 25:
            chunks.append(txt)
    if chunks:
        return "\n".join(chunks)[:max_chars].strip()
    return _clean_html(body)[:max_chars].strip()


def _parse_rss_items(xml_text: str, limit: int = 5) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    if not xml_text:
        return items
    try:
        root = ET.fromstring(xml_text)
    except Exception:
        return items

    for elem in root.iter():
        tag = elem.tag.split("}")[-1].lower()
        if tag in ("item", "entry"):
            title = ""
            link = ""
            summary = ""
            pub_date = ""
            for child in elem:
                ctag = child.tag.split("}")[-1].lower()
                if ctag == "title" and child.text:
                    title = _clean_html(child.text)
                elif ctag == "link":
                    link = (child.text or child.attrib.get("href") or "").strip()
                elif ctag in ("description", "summary", "content") and child.text and not summary:
                    summary = _clean_html(child.text)[:240]
                elif ctag in ("pubdate", "published", "updated") and child.text:
                    pub_date = child.text.strip()
            if title:
                items.append(
                    {
                        "title": title,
                        "summary": summary,
                        "link": link,
                        "published": pub_date,
                    }
                )
            if len(items) >= limit:
                break
    return items


SYMBOL_ALIASES: Dict[str, str] = {
    "GOLD": "GC=F",
    "GOLD PRICE": "GC=F",
    "SPOT GOLD": "GC=F",
    "XAU": "GC=F",
    "XAUUSD": "GC=F",
    "XAU-USD": "GC=F",
    "SILVER": "SI=F",
    "XAG": "SI=F",
    "XAGUSD": "SI=F",
    "OIL": "CL=F",
    "CRUDE OIL": "CL=F",
    "WTI": "CL=F",
    "TESLA": "TSLA",
    "THE METALS COMPANY": "TMC",
    "METALS COMPANY": "TMC",
    "NVIDIA": "NVDA",
    "SP500": "^GSPC",
    "S&P 500": "^GSPC",
    "S&P500": "^GSPC",
    "SPX": "^GSPC",
    "^GSPC": "^GSPC",
    "NASDAQ 100": "^NDX",
    "NASDAQ100": "^NDX",
    "NDX": "^NDX",
    "^NDX": "^NDX",
    "DOW": "^DJI",
    "DOW JONES": "^DJI",
    "DJIA": "^DJI",
    "^DJI": "^DJI",
}

COMPANY_TICKER_ALIASES: Dict[str, str] = {
    "tesla": "TSLA",
    "the metals company": "TMC",
    "metals company": "TMC",
    "apple": "AAPL",
    "nvidia": "NVDA",
    "microsoft": "MSFT",
    "amazon": "AMZN",
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "meta": "META",
    "palantir": "PLTR",
}


async def _resolve_ticker(query: str) -> Optional[str]:
    q = (query or "").strip()
    if not q:
        return None
    ql = re.sub(r" (stock|news|shares|price|latest|about|on|for|today|the latest) ", " ", q, flags=re.I)
    ql = re.sub(r"\s+", " ", ql).strip().lower()
    if not ql:
        return None

    for name, ticker in COMPANY_TICKER_ALIASES.items():
        if name in ql:
            return ticker

    direct = re.fullmatch(r"[A-Za-z]{1,5}(?:-[A-Za-z]{2,4})?", ql)
    if direct:
        return ql.upper()

    data = await _get_json(
        "https://query1.finance.yahoo.com/v1/finance/search",
        params={"q": ql, "quotesCount": 3, "newsCount": 0},
        headers=BROWSER_HEADERS,
        timeout=TIMEOUT_SEC,
    )
    if isinstance(data, dict) and isinstance(data.get("quotes"), list):
        for quote in data["quotes"]:
            sym = (quote.get("symbol") or "").strip().upper()
            qtype = (quote.get("quoteType") or "").upper()
            if sym and qtype in ("EQUITY", "ETF", "CRYPTOCURRENCY", "FUTURE", "INDEX"):
                return sym
    return None


MARKET_INDEX_OR_FUTURES_EXACT = {
    "^VIX", "^N225", "^KS11", "^HSI", "000300.SS", "000001.SS",
    "^GDAXI", "^STOXX50E", "^GSPC", "^NDX", "^DJI",
}


def _is_futures_or_index_symbol(sym: str) -> bool:
    s = (sym or "").strip().upper()
    return s.endswith("=F") or s.startswith("^") or s in MARKET_INDEX_OR_FUTURES_EXACT


def _classify_asset_type(sym: str) -> str:
    s = (sym or "").strip().upper()
    if s.endswith("=F"):
        return "futures"
    if s.startswith("^") or s in MARKET_INDEX_OR_FUTURES_EXACT:
        return "index"
    if s in ("BTC", "BTC-USD", "BTCUSD", "BITCOIN"):
        return "crypto"
    return "equity"


async def _fetch_single_quote(raw_sym_in: str) -> Dict[str, Any]:
    raw_sym = (raw_sym_in or "").strip().upper()
    if not raw_sym:
        return {"symbol": "", "error": "missing_symbol", "result": "Need a ticker or crypto symbol for that."}

    q_cached = _QUOTE_CACHE.get(raw_sym)
    if q_cached and (time.monotonic() - q_cached[0]) < _QUOTE_CACHE_TTL_SEC:
        return q_cached[1]

    display_name = (
        "Gold (COMEX futures)"
        if raw_sym in ("GOLD", "GOLD PRICE", "SPOT GOLD", "XAU", "XAUUSD", "XAU-USD")
        else raw_sym
    )
    sym = SYMBOL_ALIASES.get(raw_sym, raw_sym)
    asset_type = _classify_asset_type(sym)
    strict_market = _is_futures_or_index_symbol(sym) or _is_futures_or_index_symbol(raw_sym)

    if sym in ("BTC", "BTC-USD", "BTCUSD", "BITCOIN"):
        cg = await _get_json(
            "https://api.coingecko.com/api/v3/simple/price",
            params={"ids": "bitcoin", "vs_currencies": "usd", "include_24hr_change": "true"},
            timeout=TIMEOUT_SEC,
        )
        if isinstance(cg, dict) and isinstance(cg.get("bitcoin"), dict) and cg["bitcoin"].get("usd") is not None:
            price = float(cg["bitcoin"]["usd"])
            chg = cg["bitcoin"].get("usd_24h_change")
            msg = f"Bitcoin is around ${price:,.2f}"
            if chg is not None:
                msg += f" ({float(chg):+.2f}% over 24 hours)"
            out = {
                "symbol": raw_sym,
                "resolved_symbol": "BTC-USD",
                "asset_type": "crypto",
                "price": price,
                "change_pct": float(chg) if chg is not None else None,
                "source": "CoinGecko",
                "result": msg + ".",
            }
            _ttl_cache_set(_QUOTE_CACHE, raw_sym, (time.monotonic(), out), _QUOTE_CACHE_MAX)
            return out

    if FINNHUB_API_KEY and not strict_market and "-" not in sym and "=" not in sym:
        data = await _get_json(
            "https://finnhub.io/api/v1/quote",
            params={"symbol": sym, "token": FINNHUB_API_KEY},
            timeout=TIMEOUT_SEC,
        )
        if isinstance(data, dict) and data.get("c"):
            price = float(data["c"])
            change = data.get("d")
            pct = data.get("dp")
            day_high = data.get("h")
            day_low = data.get("l")
            msg = f"{display_name} is at ${price:,.2f}"
            if change is not None and pct is not None:
                msg += f" ({float(change):+.2f}, {float(pct):+.2f}%)"
            if day_high is not None and day_low is not None:
                msg += f", day high ${float(day_high):,.2f}, day low ${float(day_low):,.2f}"
            out = {
                "symbol": raw_sym,
                "resolved_symbol": sym,
                "asset_type": asset_type,
                "price": price,
                "change": float(change) if change is not None else None,
                "change_pct": float(pct) if pct is not None else None,
                "day_high": float(day_high) if day_high is not None else None,
                "day_low": float(day_low) if day_low is not None else None,
                "source": "Finnhub",
                "result": msg + ".",
            }
            _ttl_cache_set(_QUOTE_CACHE, raw_sym, (time.monotonic(), out), _QUOTE_CACHE_MAX)
            return out

    yahoo = await _get_json(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{quote_plus(sym)}",
        params={"interval": "1d", "range": "5d"},
        headers=BROWSER_HEADERS,
        timeout=TIMEOUT_SEC,
    )
    if isinstance(yahoo, dict):
        results = yahoo.get("chart", {}).get("result") or []
        if results:
            meta = results[0].get("meta", {})
            price = meta.get("regularMarketPrice")
            day_high = meta.get("regularMarketDayHigh")
            day_low = meta.get("regularMarketDayLow")
            market_time = meta.get("regularMarketTime")
            quote_series = ((results[0].get("indicators") or {}).get("quote") or [{}])[0]
            closes = quote_series.get("close") or []
            highs = quote_series.get("high") or []
            lows = quote_series.get("low") or []
            timestamps = results[0].get("timestamp") or []

            valid_closes = [
                (idx, float(val))
                for idx, val in enumerate(closes)
                if val is not None
            ]

            if price is None and valid_closes:
                last_idx, price = valid_closes[-1]
                if last_idx < len(timestamps):
                    market_time = timestamps[last_idx]
                if day_high is None and last_idx < len(highs) and highs[last_idx] is not None:
                    day_high = highs[last_idx]
                if day_low is None and last_idx < len(lows) and lows[last_idx] is not None:
                    day_low = lows[last_idx]
            else:
                if day_high is None:
                    for val in reversed(highs):
                        if val is not None:
                            day_high = val
                            break
                if day_low is None:
                    for val in reversed(lows):
                        if val is not None:
                            day_low = val
                            break

            prev = meta.get("previousClose")
            if prev is None and len(valid_closes) >= 2:
                prev = valid_closes[-2][1]
            if prev is None:
                prev = meta.get("chartPreviousClose")

            if price is not None:
                price_f = float(price)
                diff = None
                pct = None
                msg = f"{display_name} ({asset_type}) last traded at {price_f:,.2f}"
                if prev is not None and float(prev) != 0.0:
                    prev_f = float(prev)
                    diff = price_f - prev_f
                    pct = (diff / prev_f) * 100.0
                    direction = "up" if diff > 0 else ("down" if diff < 0 else "flat")
                    msg += f" ({direction} {abs(diff):,.2f}, {pct:+.2f}% vs prior close {prev_f:,.2f})"
                if day_high is not None and day_low is not None:
                    msg += f", day high {float(day_high):,.2f}, day low {float(day_low):,.2f}"
                as_of_str = _format_ts(market_time) if market_time else None
                if as_of_str:
                    msg += f" as of {as_of_str}"
                out = {
                    "symbol": raw_sym,
                    "resolved_symbol": sym,
                    "asset_type": asset_type,
                    "price": price_f,
                    "change": round(diff, 4) if diff is not None else None,
                    "change_pct": round(pct, 4) if pct is not None else None,
                    "day_high": float(day_high) if day_high is not None else None,
                    "day_low": float(day_low) if day_low is not None else None,
                    "as_of": as_of_str,
                    "source": "Yahoo Finance Chart",
                    "result": msg + ".",
                }
                _ttl_cache_set(_QUOTE_CACHE, raw_sym, (time.monotonic(), out), _QUOTE_CACHE_MAX)
                return out

    # Strict guardrail: never fall back to web search or historical scrape blobs for futures/indices
    if strict_market:
        err_msg = f"No live {asset_type} quote is available on the free feed for {raw_sym} (no timestamped feed); web-search fallback is disabled."
        return {
            "symbol": raw_sym,
            "resolved_symbol": sym,
            "asset_type": asset_type,
            "error": "unsupported_free_feed",
            "as_of": None,
            "source": "none",
            "result": err_msg,
        }

    fb = await search_chain(f"{raw_sym} last closing price high low USD", limit=2)
    if fb:
        return {
            "symbol": raw_sym,
            "resolved_symbol": sym,
            "asset_type": asset_type,
            "source": fb[0]["source"],
            "result": f"{fb[0]['title']}: {fb[0]['snippet']}",
        }

    return {
        "symbol": raw_sym,
        "resolved_symbol": sym,
        "asset_type": asset_type,
        "error": "quote_unavailable",
        "result": f"Couldn't pull a live or last closing quote for {display_name} right now.",
    }


@app.post("/tools/get_quote")
async def get_quote(
    req: QuoteRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    async def _impl(req) -> Dict[str, Any]:
        batch_syms = [s.strip().upper() for s in (req.symbols or []) if (s or "").strip()]
        if batch_syms:
            tasks = [
                asyncio.wait_for(_fetch_single_quote(s), timeout=TIMEOUT_SEC + 1.0)
                for s in batch_syms[:20]
            ]
            gathered = await asyncio.gather(*tasks, return_exceptions=True)
            quotes: List[Dict[str, Any]] = []
            lines: List[str] = []
            for s, item in zip(batch_syms[:20], gathered):
                if isinstance(item, dict):
                    quotes.append(item)
                    lines.append(f"- {item.get('result', '')}")
                else:
                    err_item = {
                        "symbol": s,
                        "error": "timeout_or_error",
                        "result": f"Timed out or failed fetching {s}.",
                    }
                    quotes.append(err_item)
                    lines.append(f"- {err_item['result']}")
            return {"quotes": quotes, "result": "\n".join(lines)}
    
        raw_sym = (req.symbol or "").strip().upper()
        if not raw_sym:
            return {"result": "Need a ticker or crypto symbol for that."}
        try:
            return await asyncio.wait_for(_fetch_single_quote(raw_sym), timeout=TIMEOUT_SEC + 1.0)
        except asyncio.TimeoutError:
            return {"symbol": raw_sym, "error": "timeout", "result": f"Quote lookup for {raw_sym} timed out."}
    return await _run_with_budget(_impl(req), FAST_ROUTE_TIMEOUT_SEC, 'get_quote', {"error": "timeout", "result": "Quote lookup timed out."})

@app.post("/tools/log_call")
async def log_call(
    req: LogCallRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    async def _impl(req) -> Dict[str, Any]:
        raw_mins = req.minutes if req.minutes is not None else (req.duration_minutes or 0.0)
        mins = max(0.0, float(raw_mins))
        tracker_usage = _normalize_tracker_usage(await asyncio.to_thread(tracker_add_minutes, mins))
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
    return await _run_with_budget(_impl(req), USAGE_ROUTE_TIMEOUT_SEC, 'log_call', {"status": "timeout", "result": "Call logging timed out."})


@app.post("/tools/get_usage")
async def get_usage(x_api_key: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    async def _impl() -> Dict[str, Any]:
        tracker_usage = _normalize_tracker_usage(await asyncio.to_thread(tracker_get_usage))
        usage = _load_usage()
        msg = (
            f"For {tracker_usage['month']}, you have used {tracker_usage['used_minutes']} minutes "
            f"with {tracker_usage['remaining_minutes']} minutes remaining "
            f"(limit: {tracker_usage['limit_minutes']} minutes, total calls logged: {usage['total_calls']})."
        )
        return {"usage": {**usage, **tracker_usage}, "result": msg}
    return await _run_with_budget(_impl(), USAGE_ROUTE_TIMEOUT_SEC, 'get_usage', {"error": "timeout", "result": "Usage lookup timed out."})


@app.post("/tools/read_emails")
async def read_emails(
    req: EmailReadRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    max_results = max(1, min(int(req.max_results or 5), 20))
    q = (req.query or "").strip()
    params: Dict[str, Any] = {"maxResults": max_results}
    explicit_folder_query = bool(
        re.search(r"\b(?:in|label):(?:sent|spam|trash|drafts|archive|all)\b", q, flags=re.I)
    )
    if req.label:
        params["labelIds"] = [req.label.strip().upper()]
    elif not explicit_folder_query:
        params["labelIds"] = ["INBOX"]
    if q:
        params["q"] = q
    data, err = await _gmail_request("GET", "/messages", params=params)
    if err:
        return {"error": err, "result": f"Couldn't read emails: {err}"}

    msg_refs = data.get("messages") or [] if isinstance(data, dict) else []
    if not msg_refs:
        return {"messages": [], "result": "No matching emails found."}

    messages_out: List[Dict[str, str]] = []
    lines: List[str] = []
    for ref in msg_refs[:max_results]:
        msg_id = ref.get("id")
        if not msg_id:
            continue
        detail, derr = await _gmail_request(
            "GET", f"/messages/{msg_id}", params={"format": "full"}
        )
        if derr or not isinstance(detail, dict):
            continue
        headers = (detail.get("payload") or {}).get("headers") or []
        subject = _extract_header(headers, "Subject") or "(no subject)"
        sender = _extract_header(headers, "From") or "(unknown sender)"
        date_str = _extract_header(headers, "Date") or ""
        snippet = (detail.get("snippet") or "").strip()
        body_text = _extract_message_body(detail.get("payload") or {})[:800]
        messages_out.append({
            "id": msg_id,
            "from": sender,
            "subject": subject,
            "date": date_str,
            "snippet": snippet,
            "body": body_text,
        })
        lines.append(f"- [{msg_id}] From: {sender} | Subject: {subject} | {snippet or body_text[:180]}")

    summary = "\n".join(lines) if lines else "No matching emails found."
    return {"messages": messages_out, "result": summary}


@app.post("/tools/send_email")
async def send_email(
    req: EmailSendRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    to_addr = (req.to or "").strip()
    subject = (req.subject or "").strip()
    body = req.body or ""
    if not to_addr:
        return {"error": "Missing recipient", "result": "Need a recipient email address to send an email."}

    msg = EmailMessage()
    msg["To"] = to_addr
    msg["Subject"] = subject or "(no subject)"
    msg.set_content(body)
    raw_b64 = base64.urlsafe_b64encode(msg.as_bytes()).decode("utf-8")

    data, err = await _gmail_request("POST", "/messages/send", json_body={"raw": raw_b64})
    if err:
        return {"error": err, "result": f"Couldn't send email: {err}"}

    msg_id = (data or {}).get("id", "")
    return {"id": msg_id, "result": f"Email sent to {to_addr} (subject: {subject or '(no subject)'})."}


@app.post("/tools/trash_email")
async def trash_email(
    req: EmailTrashRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    msg_id = (req.message_id or "").strip()
    if not msg_id:
        return {"error": "Missing message_id", "result": "Need a message_id to move an email to trash."}

    data, err = await _gmail_request("POST", f"/messages/{msg_id}/trash")
    if err:
        return {"error": err, "result": f"Couldn't trash email: {err}"}

    return {"id": (data or {}).get("id", msg_id), "result": f"Moved email {msg_id} to trash."}


@app.post("/tools/read_spam_emails")
async def read_spam_emails(
    req: EmailReadRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    max_results = max(1, min(int(req.max_results or 5), 20))
    q = (req.query or "").strip()
    params: Dict[str, Any] = {
        "maxResults": max_results,
        "labelIds": ["SPAM"],
    }
    if q:
        params["q"] = q
    data, err = await _gmail_request("GET", "/messages", params=params)
    if err:
        return {"error": err, "result": f"Couldn't read spam emails: {err}"}

    msg_refs = data.get("messages") or [] if isinstance(data, dict) else []
    if not msg_refs:
        return {"messages": [], "result": "No matching spam emails found."}

    messages_out: List[Dict[str, str]] = []
    lines: List[str] = []
    for ref in msg_refs[:max_results]:
        msg_id = ref.get("id")
        if not msg_id:
            continue
        detail, derr = await _gmail_request(
            "GET", f"/messages/{msg_id}", params={"format": "full"}
        )
        if derr or not isinstance(detail, dict):
            continue
        headers = (detail.get("payload") or {}).get("headers") or []
        subject = _extract_header(headers, "Subject") or "(no subject)"
        sender = _extract_header(headers, "From") or "(unknown sender)"
        date_str = _extract_header(headers, "Date") or ""
        snippet = (detail.get("snippet") or "").strip()
        body_text = _extract_message_body(detail.get("payload") or {})[:800]
        messages_out.append({
            "id": msg_id,
            "from": sender,
            "subject": subject,
            "date": date_str,
            "snippet": snippet,
            "body": body_text,
        })
        lines.append(f"- [{msg_id}] From: {sender} | Subject: {subject} | {snippet or body_text[:180]}")

    summary = "\n".join(lines) if lines else "No matching spam emails found."
    return {"messages": messages_out, "result": summary}


@app.post("/tools/trash_emails")
async def trash_emails(
    req: EmailTrashRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    target_ids: List[str] = []
    for mid in (req.message_ids or []):
        cleaned = (mid or "").strip()
        if cleaned and cleaned not in target_ids:
            target_ids.append(cleaned)
    single_id = (req.message_id or "").strip()
    if single_id and single_id not in target_ids:
        target_ids.append(single_id)

    q = (req.query or "").strip()
    max_results = max(1, min(int(req.max_results or 10), 20))
    if not target_ids and q:
        listed, lerr = await _gmail_request(
            "GET", "/messages", params={"q": q, "maxResults": max_results}
        )
        if lerr:
            return {"error": lerr, "result": f"Couldn't find emails to trash: {lerr}"}
        for ref in (listed or {}).get("messages") or []:
            mid = (ref.get("id") or "").strip()
            if mid and mid not in target_ids:
                target_ids.append(mid)

    if not target_ids:
        return {"trashed": [], "result": "No matching emails found to move to trash."}

    trashed_ids: List[str] = []
    errors: List[str] = []
    for mid in target_ids[:max_results]:
        _, err = await _gmail_request("POST", f"/messages/{mid}/trash")
        if err:
            errors.append(f"{mid}: {err}")
        else:
            trashed_ids.append(mid)

    if trashed_ids and not errors:
        return {
            "trashed": trashed_ids,
            "result": f"Moved {len(trashed_ids)} email(s) to trash.",
        }
    if trashed_ids and errors:
        return {
            "trashed": trashed_ids,
            "errors": errors,
            "result": f"Moved {len(trashed_ids)} email(s) to trash, with {len(errors)} error(s).",
        }
    return {
        "trashed": [],
        "errors": errors,
        "result": f"Couldn't trash emails: {'; '.join(errors)}",
    }


SMS_FOOTER = " *send reply to 949.620.0762 or assistant.cora@gmail.com"
SMS_MAX_TOTAL_CHARS = 155
SMS_MAX_BODY_CHARS = SMS_MAX_TOTAL_CHARS - len(SMS_FOOTER)  # 100 chars

GSM7_BASIC = set(
    "@£$¥èéùìòÇ\nØø\rÅåΔ_ΦΓΛΩΠΨΣΘΞÆæßÉ !\"#¤%&'()*+,-./0123456789:;<=>?"
    "¡ABCDEFGHIJKLMNOPQRSTUVWXYZÄÖÑÜ§¿abcdefghijklmnopqrstuvwxyzäöñüà"
)
GSM7_EXT = set(r"^{}\[~]|€")


def _check_and_sanitize_sms_body(raw_body: str) -> Tuple[Optional[str], Optional[str]]:
    text = (raw_body or "").strip()
    if not text:
        return None, "Need a message to send."

    # Reject curly quotes, emojis, or non-GSM-7/ASCII characters
    for ch in text:
        if ch in ("“", "”", "‘", "’"):
            return None, "Curly quotes are not allowed in texts. Please rephrase with plain quotes and edit your message."
        if ord(ch) > 127 or (ch not in GSM7_BASIC and ch not in GSM7_EXT):
            return None, "Emojis or unsupported characters are not allowed in texts. Please edit your message using plain text only."

    # Collapse whitespace to single spaces for predictable SMS framing
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) > SMS_MAX_BODY_CHARS:
        over_by = len(cleaned) - SMS_MAX_BODY_CHARS
        return (
            None,
            f"That text is {len(cleaned) + len(SMS_FOOTER)} characters with the footer, which is {over_by} over the 155-character limit. Please edit and shorten your message.",
        )
    return cleaned, None


def _normalize_us_phone(raw_phone: str) -> str:
    digits = re.sub(r"\D", "", raw_phone or "")
    if len(digits) == 10:
        return f"+1{digits}"
    if len(digits) == 11 and digits.startswith("1"):
        return f"+{digits}"
    return (raw_phone or "").strip()


@app.post("/tools/send_sms")
async def send_sms(
    req: SmsSendRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    phone = _normalize_us_phone(req.phone)
    if not phone:
        return {"error": "missing_phone", "result": "Need a recipient phone number to send a text."}

    if not TEXTBELT_API_KEY:
        return {"error": "missing_api_key", "result": "Textbelt API key is not configured on the server."}

    cleaned_body, err_msg = _check_and_sanitize_sms_body(req.message)
    if err_msg or cleaned_body is None:
        return {"error": "invalid_message", "result": err_msg or "Please edit your text message."}

    final_message = f"{cleaned_body}{SMS_FOOTER}"
    if len(final_message) > SMS_MAX_TOTAL_CHARS:
        return {
            "error": "length_exceeded",
            "result": f"That text is {len(final_message)} characters, over the 155-character limit. Please edit your message.",
        }

    client, owns = _get_client()
    try:
        resp = await client.post(
            "https://textbelt.com/text",
            data={
                "phone": phone,
                "message": final_message,
                "key": TEXTBELT_API_KEY,
            },
            timeout=10.0,
        )
        data = resp.json() if resp.text else {}
    except Exception as exc:
        print(f"[send_sms] request_failed phone={phone!r} error={exc!r}", flush=True)
        return {"error": "request_failed", "result": f"Couldn't send the text to {phone}: {exc}"}
    finally:
        if owns:
            await client.aclose()

    if resp.status_code >= 400 or not isinstance(data, dict) or not data.get("success"):
        reason = (data or {}).get("error") or f"HTTP {resp.status_code}"
        print(f"[send_sms] textbelt_failed phone={phone!r} status={resp.status_code} reason={reason!r} response={data!r}", flush=True)
        return {"error": "textbelt_failed", "provider_response": data, "result": f"Text to {phone} failed: {reason}"}

    return {
        "success": True,
        "text_id": data.get("textId", ""),
        "quota_remaining": data.get("quotaRemaining"),
        "char_count": len(final_message),
        "result": f"Sent your text to {phone}.",
    }


@app.post("/tools/read_sms")
async def read_sms(
    req: SmsReadRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    return {"result": "Texts aren't hooked up yet."}


WMO_WEATHER_CODES: Dict[int, str] = {
    0: "clear", 1: "mostly clear", 2: "partly cloudy", 3: "overcast",
    45: "foggy", 48: "freezing fog", 51: "light drizzle", 53: "drizzle",
    55: "heavy drizzle", 61: "light rain", 63: "rain", 65: "heavy rain",
    71: "light snow", 73: "snow", 75: "heavy snow", 80: "light showers",
    81: "showers", 82: "heavy showers", 95: "thunderstorms",
    96: "thunderstorms with hail", 99: "severe thunderstorms with hail",
}


def _deg_to_compass(deg: Optional[float]) -> str:
    if deg is None:
        return ""
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    idx = int((float(deg) + 22.5) // 45) % 8
    return dirs[idx]


@app.post("/tools/get_weather")
async def get_weather(
    req: QueryRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    async def _impl(req) -> Dict[str, Any]:
        loc = (req.location or req.query or "").strip()
        if not loc:
            msg = "Tell me which city or location you want the weather for."
            return {"summary": msg, "result": msg}
    
        geo = await _geocode_city(loc)
        lat: Optional[float] = geo[0] if geo else None
        lon: Optional[float] = geo[1] if geo else None
    
        if lat is not None and lon is not None:
            om = await _get_json(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,relative_humidity_2m,precipitation,rain,snowfall,weather_code,wind_speed_10m,wind_direction_10m,wind_gusts_10m",
                    "temperature_unit": "fahrenheit",
                    "wind_speed_unit": "mph",
                    "precipitation_unit": "inch",
                    "timezone": "auto",
                },
            )
            if isinstance(om, dict) and isinstance(om.get("current"), dict):
                cur = om["current"]
                temp = cur.get("temperature_2m")
                if temp is not None:
                    cond = WMO_WEATHER_CODES.get(int(cur.get("weather_code", 0)), "mixed conditions")
                    w_spd = cur.get("wind_speed_10m")
                    w_dir = _deg_to_compass(cur.get("wind_direction_10m"))
                    w_gst = cur.get("wind_gusts_10m")
                    precip = cur.get("precipitation", 0.0)
                    hum = cur.get("relative_humidity_2m")
                    parts = [f"In {loc}, it's {round(float(temp))}°F and {cond}"]
                    if w_spd is not None:
                        wind_txt = f"wind {w_dir} at {round(float(w_spd))} mph" if w_dir else f"wind {round(float(w_spd))} mph"
                        if w_gst is not None and float(w_gst) > float(w_spd) + 3:
                            wind_txt += f" (gusts {round(float(w_gst))} mph)"
                        parts.append(wind_txt)
                    if precip is not None and float(precip) > 0:
                        parts.append(f"precipitation {float(precip):.2f} in")
                    else:
                        parts.append("no precipitation")
                    if hum is not None:
                        parts.append(f"humidity {round(float(hum))}%")
                    msg = ", ".join(parts) + "."
                    return {"source": "Open-Meteo", "location": loc, "summary": msg, "result": msg}
    
        if lat is not None and lon is not None:
            pts = await _get_json(f"https://api.weather.gov/points/{lat:.4f},{lon:.4f}")
            hourly_url = ((pts or {}).get("properties") or {}).get("forecastHourly") if isinstance(pts, dict) else None
            if hourly_url:
                hr = await _get_json(hourly_url)
                periods = ((hr or {}).get("properties") or {}).get("periods") or []
                if periods:
                    p0 = periods[0]
                    temp = p0.get("temperature")
                    unit = p0.get("temperatureUnit", "F")
                    cond = p0.get("shortForecast", "")
                    w_spd = p0.get("windSpeed", "")
                    w_dir = p0.get("windDirection", "")
                    pop = ((p0.get("probabilityOfPrecipitation") or {}).get("value"))
                    parts = [f"In {loc}, it's {temp}°{unit} and {cond.lower()}"]
                    if w_spd:
                        parts.append(f"wind {w_dir} {w_spd}".strip())
                    if pop is not None:
                        parts.append(f"{pop}% chance of precipitation")
                    msg = ", ".join(parts) + "."
                    return {"source": "NWS", "location": loc, "summary": msg, "result": msg}
    
        wttr = await _get_json(f"https://wttr.in/{quote_plus(loc)}", params={"format": "j1"})
        if isinstance(wttr, dict) and isinstance(wttr.get("current_condition"), list) and wttr["current_condition"]:
            cc = wttr["current_condition"][0]
            temp_f = cc.get("temp_F")
            desc = ((cc.get("weatherDesc") or [{}])[0]).get("value", "")
            w_mph = cc.get("windspeedMiles")
            w_dir = cc.get("winddir16Point", "")
            precip_in = cc.get("precipInches", "0")
            if temp_f is not None:
                parts = [f"In {loc}, it's {temp_f}°F and {desc.lower()}"]
                if w_mph is not None:
                    parts.append(f"wind {w_dir} at {w_mph} mph".strip())
                if precip_in and float(precip_in) > 0:
                    parts.append(f"precipitation {precip_in} in")
                else:
                    parts.append("no precipitation")
                msg = ", ".join(parts) + "."
                return {"source": "wttr.in", "location": loc, "summary": msg, "result": msg}
    
        if OPENWEATHER_API_KEY:
            owm = await _get_json(
                "https://api.openweathermap.org/data/2.5/weather",
                params={"q": loc, "appid": OPENWEATHER_API_KEY, "units": "imperial"},
            )
            if isinstance(owm, dict) and isinstance(owm.get("main"), dict) and owm["main"].get("temp") is not None:
                temp = owm["main"]["temp"]
                hum = owm["main"].get("humidity")
                cond = ((owm.get("weather") or [{}])[0]).get("description", "")
                wind = owm.get("wind") or {}
                w_spd = wind.get("speed")
                w_dir = _deg_to_compass(wind.get("deg"))
                rain = (owm.get("rain") or {}).get("1h")
                parts = [f"In {loc}, it's {round(float(temp))}°F and {cond}"]
                if w_spd is not None:
                    parts.append(f"wind {w_dir} at {round(float(w_spd))} mph".strip())
                if rain:
                    parts.append(f"rain {rain} mm/h")
                else:
                    parts.append("no precipitation")
                if hum is not None:
                    parts.append(f"humidity {hum}%")
                msg = ", ".join(parts) + "."
                return {"source": "OpenWeatherMap", "location": loc, "summary": msg, "result": msg}
    
        msg = f"Couldn't pull current weather for {loc} right now."
        return {"location": loc, "summary": msg, "result": msg}
    return await _run_with_budget(_impl(req), FAST_ROUTE_TIMEOUT_SEC, 'get_weather', {"summary": "Weather lookup timed out.", "result": "Weather lookup timed out."})


CITY_TIMEZONES: Dict[str, str] = {
    "los angeles": "America/Los_Angeles", "california": "America/Los_Angeles",
    "sacramento": "America/Los_Angeles", "san francisco": "America/Los_Angeles",
    "san diego": "America/Los_Angeles", "fresno": "America/Los_Angeles",
    "seattle": "America/Los_Angeles", "portland": "America/Los_Angeles",
    "las vegas": "America/Los_Angeles", "phoenix": "America/Phoenix",
    "denver": "America/Denver", "salt lake city": "America/Denver",
    "oklahoma city": "America/Chicago", "salina": "America/Chicago",
    "chicago": "America/Chicago", "dallas": "America/Chicago",
    "houston": "America/Chicago", "new york": "America/New_York",
    "nyc": "America/New_York", "washington": "America/New_York",
    "washington dc": "America/New_York", "boston": "America/New_York",
    "miami": "America/New_York", "atlanta": "America/New_York",
    "lykens": "America/New_York", "honolulu": "Pacific/Honolulu",
    "anchorage": "America/Anchorage", "london": "Europe/London",
    "paris": "Europe/Paris", "berlin": "Europe/Berlin",
    "tokyo": "Asia/Tokyo", "seoul": "Asia/Seoul",
    "shanghai": "Asia/Shanghai", "sydney": "Australia/Sydney",
    "toronto": "America/Toronto",
}


def resolve_timezone(location_or_tz: Optional[str]) -> Tuple[str, ZoneInfo]:
    if not location_or_tz:
        return DEFAULT_TZ_NAME, DEFAULT_TZ
    raw = location_or_tz.strip()
    low = raw.lower()
    if low in CITY_TIMEZONES:
        tz_id = CITY_TIMEZONES[low]
        return tz_id, ZoneInfo(tz_id)
    for city, tz_id in CITY_TIMEZONES.items():
        if city in low:
            return tz_id, ZoneInfo(tz_id)
    try:
        return raw, ZoneInfo(raw)
    except Exception:
        return DEFAULT_TZ_NAME, DEFAULT_TZ


@app.post("/tools/get_time")
async def get_time(
    req: QueryRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    async def _impl(req) -> Dict[str, Any]:
        target = req.tz_name or req.location or req.query
        tz_id, tz = resolve_timezone(target)
        now = datetime.now(tz)
        summary = (
            f"It is {now.strftime('%I:%M %p')} on {now.strftime('%A, %B %d, %Y')} in California."
            if tz_id == "America/Los_Angeles"
            else f"It is {now.strftime('%I:%M %p')} on {now.strftime('%A, %B %d, %Y')} ({tz_id})."
        )
        return {
            "timezone": tz_id,
            "date": now.strftime("%A, %B %d, %Y"),
            "time": now.strftime("%I:%M:%S %p"),
            "iso": now.isoformat(),
            "summary": summary,
            "result": summary,
        }
    return await _run_with_budget(_impl(req), FAST_ROUTE_TIMEOUT_SEC, 'get_time', {"summary": "Time lookup timed out.", "result": "Time lookup timed out."})


LENGTH_TO_METERS = {
    "m": 1.0, "meter": 1.0, "meters": 1.0, "km": 1000.0, "kilometer": 1000.0, "kilometers": 1000.0,
    "cm": 0.01, "centimeter": 0.01, "centimeters": 0.01, "mm": 0.001, "millimeter": 0.001, "millimeters": 0.001,
    "mi": 1609.344, "mile": 1609.344, "miles": 1609.344, "ft": 0.3048, "foot": 0.3048, "feet": 0.3048,
    "in": 0.0254, "inch": 0.0254, "inches": 0.0254, "yd": 0.9144, "yard": 0.9144, "yards": 0.9144,
}
MASS_TO_KG = {
    "kg": 1.0, "kilogram": 1.0, "kilograms": 1.0, "g": 0.001, "gram": 0.001, "grams": 0.001,
    "mg": 1e-6, "milligram": 1e-6, "milligrams": 1e-6, "lb": 0.45359237, "lbs": 0.45359237,
    "pound": 0.45359237, "pounds": 0.45359237, "oz": 0.028349523125, "ounce": 0.028349523125, "ounces": 0.028349523125,
}
VOLUME_TO_LITERS = {
    "l": 1.0, "liter": 1.0, "liters": 1.0, "ml": 0.001, "milliliter": 0.001, "milliliters": 0.001,
    "gal": 3.785411784, "gallon": 3.785411784, "gallons": 3.785411784, "qt": 0.946352946, "quart": 0.946352946, "quarts": 0.946352946,
    "pt": 0.473176473, "pint": 0.473176473, "pints": 0.473176473, "cup": 0.2365882365, "cups": 0.2365882365,
    "tbsp": 0.01478676478125, "tablespoon": 0.01478676478125, "tablespoons": 0.01478676478125,
    "tsp": 0.00492892159375, "teaspoon": 0.00492892159375, "teaspoons": 0.00492892159375,
    "floz": 0.0295735295625, "fl_oz": 0.0295735295625, "fluid_ounce": 0.0295735295625, "fluid_ounces": 0.0295735295625,
}
SPEED_TO_MPS = {
    "mps": 1.0, "m/s": 1.0, "kph": 1.0 / 3.6, "km/h": 1.0 / 3.6, "kmh": 1.0 / 3.6,
    "mph": 0.44704, "mi/h": 0.44704, "knot": 0.514444, "knots": 0.514444,
}


def _convert_units(val: float, u_from: str, u_to: str) -> Optional[float]:
    f = u_from.strip().lower().replace(" ", "_")
    t = u_to.strip().lower().replace(" ", "_")
    temp_aliases = {"c": "C", "celsius": "C", "f": "F", "fahrenheit": "F", "k": "K", "kelvin": "K"}
    if f in temp_aliases and t in temp_aliases:
        sf, st = temp_aliases[f], temp_aliases[t]
        if sf == st:
            return val
        c = val if sf == "C" else ((val - 32.0) * 5.0 / 9.0 if sf == "F" else val - 273.15)
        if st == "C":
            return c
        if st == "F":
            return c * 9.0 / 5.0 + 32.0
        return c + 273.15
    for table in (LENGTH_TO_METERS, MASS_TO_KG, VOLUME_TO_LITERS, SPEED_TO_MPS):
        if f in table and t in table:
            return val * table[f] / table[t]
    return None


@app.post("/tools/convert_units")
async def convert_units(
    req: QueryRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    async def _impl(req) -> Dict[str, Any]:
        val, u_from, u_to = req.value, req.from_unit, req.to_unit
        if val is None or not u_from or not u_to:
            m = re.search(r"(-?\d+(?:\.\d+)?)\s*([a-zA-Z/°]+)\s+(?:to|in)\s+([a-zA-Z/°]+)", req.query or "")
            if m:
                val, u_from, u_to = float(m.group(1)), m.group(2), m.group(3)
        if val is None or not u_from or not u_to:
            msg = "Need the number and both units to convert."
            return {"error": msg, "summary": msg, "result": msg}
        converted = _convert_units(val, u_from, u_to)
        if converted is None:
            msg = f"Can't convert {u_from} to {u_to} directly."
            return {"error": msg, "summary": msg, "result": msg}
        rounded = round(converted, 4)
        summary = f"{val} {u_from} is {rounded} {u_to}."
        return {"value": val, "from_unit": u_from, "to_unit": u_to, "result": summary, "converted": rounded, "summary": summary}
    return await _run_with_budget(_impl(req), FAST_ROUTE_TIMEOUT_SEC, 'convert_units', {"summary": "Unit conversion timed out.", "result": "Unit conversion timed out."})


async def _search_tavily(query: str, limit: int) -> List[Dict[str, str]]:
    if not TAVILY_API_KEY:
        return []
    data = await _post_json("https://api.tavily.com/search", {"api_key": TAVILY_API_KEY, "query": query, "max_results": limit, "search_depth": "basic"})
    if data and isinstance(data.get("results"), list) and data["results"]:
        return [{"title": r.get("title", ""), "snippet": _clean_html(r.get("content", ""))[:280], "url": r.get("url", ""), "source": "tavily"} for r in data["results"][:limit]]
    return []


async def _search_exa(query: str, limit: int) -> List[Dict[str, str]]:
    if not EXA_API_KEY:
        return []
    data = await _post_json("https://api.exa.ai/search", {"query": query, "numResults": limit, "contents": {"text": {"maxCharacters": 280}}}, headers={"x-api-key": EXA_API_KEY})
    if data and isinstance(data.get("results"), list) and data["results"]:
        return [{"title": r.get("title", ""), "snippet": _clean_html(r.get("text", ""))[:280], "url": r.get("url", ""), "source": "exa"} for r in data["results"][:limit]]
    return []


async def _search_serper(query: str, limit: int) -> List[Dict[str, str]]:
    if not SERPER_API_KEY:
        return []
    data = await _post_json("https://google.serper.dev/search", {"q": query, "num": limit}, headers={"X-API-KEY": SERPER_API_KEY})
    if data and isinstance(data.get("organic"), list) and data["organic"]:
        return [{"title": r.get("title", ""), "snippet": _clean_html(r.get("snippet", ""))[:280], "url": r.get("link", ""), "source": "serper"} for r in data["organic"][:limit]]
    return []


async def _search_serpapi(query: str, limit: int) -> List[Dict[str, str]]:
    if not SERPAPI_API_KEY:
        return []
    data = await _get_json("https://serpapi.com/search.json", params={"q": query, "num": limit, "api_key": SERPAPI_API_KEY})
    if isinstance(data, dict) and isinstance(data.get("organic_results"), list) and data["organic_results"]:
        return [{"title": r.get("title", ""), "snippet": _clean_html(r.get("snippet", ""))[:280], "url": r.get("link", ""), "source": "serpapi"} for r in data["organic_results"][:limit]]
    return []


async def _search_ddg(query: str, limit: int) -> List[Dict[str, str]]:
    ddg = await _get_json(
        "https://api.duckduckgo.com/",
        params={"q": query, "format": "json", "no_html": "1"},
        timeout=FALLBACK_SEARCH_TIMEOUT_SEC,
    )
    if not ddg:
        return []
    out: List[Dict[str, str]] = []
    if ddg.get("AbstractText"):
        out.append({"title": ddg.get("Heading") or query, "snippet": _clean_html(ddg["AbstractText"])[:280], "url": ddg.get("AbstractURL", ""), "source": "duckduckgo"})
    for topic in ddg.get("RelatedTopics", [])[:limit]:
        if isinstance(topic, dict) and topic.get("Text"):
            out.append({"title": topic.get("Text", "")[:80], "snippet": _clean_html(topic.get("Text", ""))[:280], "url": topic.get("FirstURL", ""), "source": "duckduckgo"})
    return out[:limit]


async def _search_wiki(query: str, limit: int) -> List[Dict[str, str]]:
    wiki = await _get_json(
        "https://en.wikipedia.org/w/api.php",
        params={"action": "opensearch", "search": query, "limit": limit, "namespace": "0", "format": "json"},
        timeout=FALLBACK_SEARCH_TIMEOUT_SEC,
    )
    if wiki and isinstance(wiki, list) and len(wiki) >= 4 and wiki[1]:
        return [{"title": wiki[1][i], "snippet": wiki[2][i] if i < len(wiki[2]) else wiki[1][i], "url": wiki[3][i] if i < len(wiki[3]) else "", "source": "wikipedia"} for i in range(min(limit, len(wiki[1])))]
    return []


async def search_chain(query: str, limit: int = 5) -> List[Dict[str, str]]:
    norm_q = re.sub(r"\s+", " ", (query or "").strip().lower())
    if not norm_q:
        return []
    safe_limit = max(1, min(int(limit or 5), 10))
    cache_key = (norm_q, safe_limit)
    cached = _SEARCH_CACHE.get(cache_key)
    if cached and (time.monotonic() - cached[0]) < _SEARCH_CACHE_TTL_SEC:
        return cached[1]

    # Sequential stop-on-first-hit for keyed providers (no parallel quota fan-out)
    ordered_keyed = [
        ("tavily", TAVILY_API_KEY, _search_tavily),
        ("serper", SERPER_API_KEY, _search_serper),
        ("exa", EXA_API_KEY, _search_exa),
    ]
    for provider_name, api_key, fn in ordered_keyed:
        if not api_key:
            continue
        try:
            res = await fn(norm_q, safe_limit)
            if isinstance(res, list) and res:
                _ttl_cache_set(_SEARCH_CACHE, cache_key, (time.monotonic(), res), _SEARCH_CACHE_MAX)
                return res
        except Exception:
            continue

    # Guarded parallel race for free no-key fallbacks with deadline
    fallback_coros = [
        asyncio.create_task(_search_ddg(norm_q, safe_limit)),
        asyncio.create_task(_search_wiki(norm_q, safe_limit)),
    ]
    try:
        done, pending = await asyncio.wait(
            fallback_coros,
            timeout=FALLBACK_SEARCH_TIMEOUT_SEC + 0.3,
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in done:
            if not task.cancelled() and task.exception() is None:
                res = task.result()
                if res:
                    for p in pending:
                        p.cancel()
                    _ttl_cache_set(_SEARCH_CACHE, cache_key, (time.monotonic(), res), _SEARCH_CACHE_MAX)
                    return res
        if pending:
            done2, _ = await asyncio.wait(pending, timeout=0.6)
            for task in done2:
                if not task.cancelled() and task.exception() is None:
                    res = task.result()
                    if res:
                        _ttl_cache_set(_SEARCH_CACHE, cache_key, (time.monotonic(), res), _SEARCH_CACHE_MAX)
                        return res
    except Exception:
        for t in fallback_coros:
            t.cancel()

    # Last-resort SerpApi fallback only when explicitly enabled
    if SERPAPI_API_KEY and ENABLE_SERPAPI_FALLBACK:
        try:
            res = await _search_serpapi(norm_q, safe_limit)
            if isinstance(res, list) and res:
                _ttl_cache_set(_SEARCH_CACHE, cache_key, (time.monotonic(), res), _SEARCH_CACHE_MAX)
                return res
        except Exception:
            pass

    return []


@app.post("/tools/web_search")
async def web_search(
    req: QueryRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    async def _impl(req) -> Dict[str, Any]:
        results = await search_chain(req.query)
        if not results:
            msg = f"Nothing came back for '{req.query}'."
            return {"results": [], "summary": msg, "result": msg}
        lines = [f"- {r['title']}: {r['snippet']}" for r in results[:3]]
        summary = "\n".join(lines)
        return {"results": results, "source": results[0]["source"], "summary": summary, "result": summary}
    return await _run_with_budget(_impl(req), RESEARCH_ROUTE_TIMEOUT_SEC, 'web_search', {"results": [], "summary": "Web search timed out.", "result": "Web search timed out."})


OPEN_ACCESS_DOMAINS = (
    "npr.org", "bbc.com", "bbc.co.uk", "cnbc.com", "marketwatch.com",
    "federalreserve.gov", "theguardian.com", "axios.com", "politico.com",
    "propublica.org", "foxnews.com", "finance.yahoo.com", "benzinga.com",
    "conservativedailynews.com", "bnonews.com",
)


def _is_likely_paywall_or_thin(text: str) -> bool:
    if not text or len(text.strip()) < 120:
        return True
    low = text.lower()
    block_markers = ("subscribe to continue reading", "sign in to read", "enable javascript", "access denied", "captcha", "cookie consent")
    return any(m in low for m in block_markers) and len(text) < 500


async def _fetch_jina_reader(url: str) -> str:
    md = await _get_text(f"https://r.jina.ai/{url}", headers={"Accept": "text/plain"}, timeout=ARTICLE_TIMEOUT_SEC)
    if not md:
        return ""
    cleaned = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", md)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned[:4500].strip()


@app.post("/tools/read_article")
async def read_article(
    req: QueryRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    async def _impl(req) -> Dict[str, Any]:
        target_url = (req.url or "").strip()
        query = (req.query or "").strip()
        if not target_url and query:
            if query.startswith("http://") or query.startswith("https://"):
                target_url = query
            else:
                hits = await search_chain(query, limit=4)
                for h in hits:
                    u = (h.get("url") or "").strip()
                    if u and any(d in u.lower() for d in OPEN_ACCESS_DOMAINS):
                        target_url = u
                        break
                if not target_url and hits and hits[0].get("url"):
                    target_url = hits[0]["url"]
        if not target_url:
            msg = "I need the article URL or headline to read the full story."
            return {"summary": msg, "result": msg}
    
        if FIRECRAWL_API_KEY:
            fc = await _post_json("https://api.firecrawl.dev/v1/scrape", {"url": target_url, "formats": ["markdown"], "onlyMainContent": True}, headers={"Authorization": f"Bearer {FIRECRAWL_API_KEY}"}, timeout=ARTICLE_TIMEOUT_SEC)
            if isinstance(fc, dict):
                md = ((fc.get("data") or {}).get("markdown") or "").strip()[:3500]
                if not _is_likely_paywall_or_thin(md):
                    return {"url": target_url, "source": "firecrawl", "content": md, "result": md}
    
        html = await _get_text(target_url, headers=BROWSER_HEADERS, timeout=ARTICLE_TIMEOUT_SEC)
        if html:
            extracted = _extract_article_text(html, max_chars=3500)
            if not _is_likely_paywall_or_thin(extracted):
                return {"url": target_url, "source": "direct_html", "content": extracted, "result": extracted}
    
        jina_text = await _fetch_jina_reader(target_url)
        if not _is_likely_paywall_or_thin(jina_text):
            return {"url": target_url, "source": "jina_reader", "content": jina_text, "result": jina_text}
    
        msg = "That article is blocked or behind a paywall, so I couldn't pull the full text right now."
        return {"url": target_url, "source": "blocked", "content": "", "result": msg}
    return await _run_with_budget(_impl(req), RESEARCH_ROUTE_TIMEOUT_SEC, 'read_article', {"source": "timeout", "content": "", "result": "Reading that article timed out."})


MARKET_NEWS_FEEDS = [
    ("CNBC Top News", "https://www.cnbc.com/id/100003114/device/rss/rss.html"),
    ("CNBC Investing / Business", "https://www.cnbc.com/id/10001147/device/rss/rss.html"),
    ("CNBC Squawk Box", "https://www.cnbc.com/id/15838368/device/rss/rss.html"),
    ("Investing.com News", "https://www.investing.com/rss/news.rss"),
    ("Seeking Alpha Market News", "https://seekingalpha.com/feed.xml"),
    ("BBC Business", "https://feeds.bbci.co.uk/news/business/rss.xml"),
    ("MarketWatch Top Stories", "https://feeds.content.dowjones.io/public/rss/mw_topstories"),
    ("Federal Reserve Press", "https://www.federalreserve.gov/feeds/press_all.xml"),
]
FED_NEWS_FEEDS = [
    ("Federal Reserve All Press", "https://www.federalreserve.gov/feeds/press_all.xml"),
    ("Federal Reserve Monetary Policy", "https://www.federalreserve.gov/feeds/press_monetary.xml"),
    ("Federal Reserve Speeches & Testimony", "https://www.federalreserve.gov/feeds/speeches_and_testimony.xml"),
]
POLITICS_NEWS_FEEDS = [
    ("NPR Politics", "https://feeds.npr.org/1014/rss.xml"),
    ("The Guardian US Politics", "https://www.theguardian.com/us-news/us-politics/rss"),
    ("Axios", "https://api.axios.com/feed/"),
    ("POLITICO", "https://rss.politico.com/politics-news.xml"),
    ("ProPublica", "https://www.propublica.org/feeds/propublica/main"),
    ("Fox News Politics", "https://moxie.foxnews.com/google-publisher/politics.xml"),
]
GENERAL_NEWS_FEEDS = [
    ("NPR News", "https://feeds.npr.org/1001/rss.xml"),
    ("The Guardian World", "https://www.theguardian.com/world/rss"),
    ("BBC News", "https://feeds.bbci.co.uk/news/rss.xml"),
    ("Axios", "https://api.axios.com/feed/"),
]
SPACE_NEWS_FEEDS = [
    ("Spaceflight Now", "https://spaceflightnow.com/feed/"),
    ("Space.com", "https://www.space.com/feeds/all"),
]


def _filter_schedule_for_scope(raw_text: str, query_low: str, today_et: datetime, tomorrow_et: datetime) -> str:
    lines = [ln.strip() for ln in (raw_text or "").splitlines() if ln.strip()]
    if not lines:
        return ""
    today_label = f"{today_et.strftime('%B')} {today_et.day}, {today_et.year}".lower()
    tomorrow_label = f"{tomorrow_et.strftime('%B')} {tomorrow_et.day}, {tomorrow_et.year}".lower()

    want_tomorrow = "tomorrow" in query_low
    want_today = "today" in query_low and not want_tomorrow
    if not want_today and not want_tomorrow:
        return "\n".join(lines[:36])

    target_labels = ["tomorrow", tomorrow_label] if want_tomorrow else ["today", today_label]
    selected: List[str] = []
    capturing = False
    for ln in lines:
        low = ln.lower()
        is_day_header = bool(
            re.match(r"^(today|tomorrow|yesterday) ", low)
            or re.match(r"^(monday|tuesday|wednesday|thursday|friday|saturday|sunday),\s+[a-z]+\s+\d+", low)
        )
        if is_day_header:
            if any(lbl in low for lbl in target_labels):
                capturing = True
                selected.append(ln)
                continue
            elif capturing:
                break
        elif capturing:
            selected.append(ln)
            if len(selected) >= 14:
                break

    return "\n".join(selected) if selected else "\n".join(lines[:28])


async def _fetch_potus_schedule(query: str = "") -> Optional[Dict[str, Any]]:
    now_et = _now_local("America/New_York")
    tomorrow_et = now_et + timedelta(days=1)
    ql = (query or "").lower()

    sources = [
        ("Kadoa POTUS Schedule", "https://www.kadoa.com/potus/schedule"),
        ("BNO News WH Pool", "https://bnonews.com/whpool"),
    ]
    for src_name, url in sources:
        html = await _get_text(url, headers=BROWSER_HEADERS, timeout=ARTICLE_TIMEOUT_SEC)
        text = _extract_article_text(html or "", max_chars=4500)
        if _is_likely_paywall_or_thin(text):
            text = await _fetch_jina_reader(url)
        if text and len(text.strip()) >= 80:
            filtered = _filter_schedule_for_scope(text, ql, now_et, tomorrow_et)
            if filtered:
                return {"category": "politics", "source": src_name, "url": url, "summary": filtered, "result": filtered}

    fb = await search_chain(f"President Trump schedule {now_et.strftime('%B %d, %Y')} {tomorrow_et.strftime('%B %d, %Y')}", limit=3)
    if fb:
        summary = "\n".join(f"- {r['title']}: {r['snippet']}" for r in fb)
        return {"category": "politics", "source": fb[0]["source"], "summary": summary, "result": summary}
    return None


async def _fetch_feeds_merged(feeds: List[Tuple[str, str]], per_feed: int = 2, total_limit: int = 6) -> Tuple[str, List[Dict[str, str]]]:
    cache_key = f"{per_feed}:{total_limit}:" + "|".join(u for _, u in feeds)
    cached = _RSS_CACHE.get(cache_key)
    if cached and (time.monotonic() - cached[0]) < _RSS_CACHE_TTL_SEC:
        return cached[1], cached[2]

    async def _one(name: str, url: str) -> Tuple[str, List[Dict[str, str]]]:
        xml_text = await _get_text(url, timeout=FEED_TIMEOUT_SEC)
        items = _parse_rss_items(xml_text or "", limit=per_feed)
        for it in items:
            it["source"] = name
        return name, items

    results = await asyncio.gather(*[_one(n, u) for n, u in feeds], return_exceptions=True)
    merged: List[Dict[str, str]] = []
    sources: List[str] = []
    for res in results:
        if isinstance(res, tuple) and res[1]:
            sources.append(res[0])
            merged.extend(res[1])
    src_str = ", ".join(sources[:3])
    out_items = merged[:total_limit]
    if out_items:
        _ttl_cache_set(_RSS_CACHE, cache_key, (time.monotonic(), src_str, out_items), _RSS_CACHE_MAX)
    return src_str, out_items


@app.post("/tools/get_news")
async def get_news(
    req: QueryRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    async def _impl(req) -> Dict[str, Any]:
        q = (req.query or "").strip()
        ql = q.lower()
        cat = (req.category or "").strip().lower()
        loc = (req.location or "").strip()
    
        if any(k in ql for k in ("schedule", "itinerary")) and any(k in ql for k in ("trump", "president", "potus", "white house")):
            sched = await _fetch_potus_schedule(q)
            if sched:
                return sched
    
        if any(k in ql for k in ("federal reserve", "fomc", "powell", "interest rate", "rate cut", "rate hike", "central bank", "fed ")):
            src_name, items = await _fetch_feeds_merged(FED_NEWS_FEEDS, per_feed=3, total_limit=6)
            if items:
                summary = "\n".join(f"- {i['title']} [{i.get('source', '')}] ({i['link']})" for i in items)
                return {"category": "fed", "source": src_name, "items": items, "summary": summary, "result": summary}
    
        if not cat:
            if any(k in ql for k in ("spacex", "starship", "nasa", "rocket", "launch", "orbit", "space")):
                cat = "space"
            elif any(k in ql for k in ("stock", "stocks", "ticker", "market", "wall street", "nasdaq", "dow", "s&p", "earnings", "fed", "inflation", "treasury", "yield", "bond", "finance", "tesla", "metals company", "tsla", "tmc", "nvidia", "nvda")):
                cat = "markets"
            elif loc or any(k in ql for k in ("salina", "lykens", "local news", "city council", "mayor")):
                cat = "local"
            elif any(k in ql for k in ("trump", "biden", "congress", "senate", "house", "election", "democrat", "republican", "gop", "maga", "white house", "politics", "supreme court")):
                cat = "politics"
            else:
                cat = "general"
    
        if cat == "markets" and q:
            sym = await _resolve_ticker(q)
            if sym:
                yf_url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={quote_plus(sym)}&region=US&lang=en-US"
                gn_stock_q = f"{sym} stock (site:cnbc.com OR site:marketwatch.com OR site:finance.yahoo.com OR site:seekingalpha.com OR site:benzinga.com)"
                gn_url = f"https://news.google.com/rss/search?q={quote_plus(gn_stock_q)}&hl=en-US&gl=US&ceid=US:en"
                yf_xml, gn_xml = await asyncio.gather(_get_text(yf_url, timeout=FEED_TIMEOUT_SEC), _get_text(gn_url, timeout=FEED_TIMEOUT_SEC))
                yf_items = _parse_rss_items(yf_xml or "", limit=4)
                gn_items = _parse_rss_items(gn_xml or "", limit=3)
                combined = yf_items + [i for i in gn_items if i["title"] not in {x["title"] for x in yf_items}]
                if combined:
                    summary = "\n".join(f"- {i['title']} ({i['link']})" for i in combined[:6])
                    return {"category": "markets", "symbol": sym, "source": f"Yahoo Finance & Stock News ({sym})", "items": combined[:6], "summary": summary, "result": summary}
    
        if cat == "markets" and FINNHUB_API_KEY:
            fin_news = await _get_json("https://finnhub.io/api/v1/news", params={"category": "general", "token": FINNHUB_API_KEY})
            if isinstance(fin_news, list) and fin_news:
                items = [{"title": n.get("headline", ""), "summary": _clean_html(n.get("summary", ""))[:220], "published": _format_ts(n.get("datetime")), "link": n.get("url", "")} for n in fin_news[:5] if n.get("headline")]
                if items:
                    summary = "\n".join(f"- {i['title']} ({i['link']})" for i in items)
                    return {"category": "markets", "source": "Finnhub", "items": items, "summary": summary, "result": summary}
    
        if cat == "markets":
            src_name, items = await _fetch_feeds_merged(MARKET_NEWS_FEEDS, per_feed=2, total_limit=6)
            if items:
                summary = "\n".join(f"- {i['title']} [{i.get('source', '')}] ({i['link']})" for i in items)
                return {"category": "markets", "source": src_name, "items": items, "summary": summary, "result": summary}
    
        if cat == "space":
            src_name, items = await _fetch_feeds_merged(SPACE_NEWS_FEEDS, per_feed=3, total_limit=5)
            if items:
                summary = "\n".join(f"- {i['title']} ({i['link']})" for i in items)
                return {"category": "space", "source": src_name, "items": items, "summary": summary, "result": summary}
    
        if cat == "local":
            local_q = loc or q or "local news"
            gn_url = f"https://news.google.com/rss/search?q={quote_plus(local_q)}&hl=en-US&gl=US&ceid=US:en"
            xml_text = await _get_text(gn_url, timeout=FEED_TIMEOUT_SEC)
            items = _parse_rss_items(xml_text or "", limit=5)
            if items:
                summary = "\n".join(f"- {i['title']} ({i['link']})" for i in items)
                return {"category": "local", "location": local_q, "source": "Google News RSS", "items": items, "summary": summary, "result": summary}
    
        if cat == "politics":
            if q:
                site_q = f"{q} (site:npr.org OR site:politico.com OR site:axios.com OR site:theguardian.com OR site:propublica.org OR site:foxnews.com)"
                gn_url = f"https://news.google.com/rss/search?q={quote_plus(site_q)}&hl=en-US&gl=US&ceid=US:en"
                xml_text = await _get_text(gn_url, timeout=FEED_TIMEOUT_SEC)
                q_items = _parse_rss_items(xml_text or "", limit=5)
                if q_items:
                    summary = "\n".join(f"- {i['title']} ({i['link']})" for i in q_items)
                    return {"category": "politics", "source": "Google News RSS", "items": q_items, "summary": summary, "result": summary}
    
            src_name, items = await _fetch_feeds_merged(POLITICS_NEWS_FEEDS, per_feed=2, total_limit=6)
            if items:
                summary = "\n".join(f"- {i['title']} [{i.get('source', '')}] ({i['link']})" for i in items)
                return {"category": "politics", "source": src_name, "items": items, "summary": summary, "result": summary}
    
        src_name, items = await _fetch_feeds_merged(GENERAL_NEWS_FEEDS, per_feed=2, total_limit=6)
        if items:
            summary = "\n".join(f"- {i['title']} [{i.get('source', '')}] ({i['link']})" for i in items)
            return {"category": cat, "source": src_name, "items": items, "summary": summary, "result": summary}
    
        fb = await search_chain(f"{q or 'latest news'} news headlines", limit=4)
        if fb:
            summary = "\n".join(f"- {r['title']}: {r['snippet']} ({r['url']})" for r in fb)
            return {"category": cat, "source": fb[0]["source"], "items": fb, "summary": summary, "result": summary}
    
        msg = "Couldn't pull fresh headlines right now."
        return {"category": cat, "items": [], "summary": msg, "result": msg}
    return await _run_with_budget(_impl(req), RESEARCH_ROUTE_TIMEOUT_SEC, 'get_news', {"items": [], "summary": "News lookup timed out.", "result": "News lookup timed out."})


ESPN_LEAGUES: Dict[str, Tuple[str, str]] = {
    "nfl": ("football", "nfl"),
    "football": ("football", "nfl"),
    "ncaaf": ("football", "college-football"),
    "cfb": ("football", "college-football"),
    "nba": ("basketball", "nba"),
    "basketball": ("basketball", "nba"),
    "ncaab": ("basketball", "mens-college-basketball"),
    "mlb": ("baseball", "mlb"),
    "baseball": ("baseball", "mlb"),
    "nhl": ("hockey", "nhl"),
    "hockey": ("hockey", "nhl"),
    "mls": ("soccer", "usa.1"),
    "epl": ("soccer", "eng.1"),
    "premier league": ("soccer", "eng.1"),
}

TEAM_ALIASES: Dict[str, Tuple[str, str, str]] = {
    "eagles": ("Philadelphia Eagles", "football", "nfl"),
    "philadelphia eagles": ("Philadelphia Eagles", "football", "nfl"),
    "chiefs": ("Kansas City Chiefs", "football", "nfl"),
    "cowboys": ("Dallas Cowboys", "football", "nfl"),
    "49ers": ("San Francisco 49ers", "football", "nfl"),
    "niners": ("San Francisco 49ers", "football", "nfl"),
    "seahawks": ("Seattle Seahawks", "football", "nfl"),
    "lakers": ("Los Angeles Lakers", "basketball", "nba"),
    "celtics": ("Boston Celtics", "basketball", "nba"),
    "warriors": ("Golden State Warriors", "basketball", "nba"),
    "dodgers": ("Los Angeles Dodgers", "baseball", "mlb"),
    "yankees": ("New York Yankees", "baseball", "mlb"),
}

WEEKDAY_MAP = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}


def _detect_sports_intent(q_low: str) -> str:
    if any(k in q_low for k in ("who next", "next game", "next time", "playing next", "upcoming", "schedule")):
        return "next_game"
    if "tomorrow" in q_low:
        return "tomorrow"
    if "yesterday" in q_low:
        return "yesterday"
    if "last week" in q_low:
        return "last_week"
    if any(k in q_low for k in ("last game", "latest game", "previous game", "last played")):
        return "last_game"
    if "today" in q_low:
        return "today"
    for wd in WEEKDAY_MAP:
        if wd in q_low:
            return f"weekday:{wd}"
    return "general"


def _espn_status_tag(ev: Dict[str, Any]) -> str:
    st = ((ev.get("status") or {}).get("type") or {})
    if st.get("completed"):
        return "FINAL"
    state = (st.get("state") or "").lower()
    if state == "in":
        return "LIVE"
    return "UPCOMING"


def _format_espn_event(ev: Dict[str, Any], tz_name: Optional[str] = None) -> Tuple[str, Optional[datetime], str]:
    tz = ZoneInfo(tz_name) if tz_name else DEFAULT_TZ
    dt_local: Optional[datetime] = None
    date_raw = ev.get("date") or ""
    if date_raw:
        try:
            dt_local = datetime.fromisoformat(date_raw.replace("Z", "+00:00")).astimezone(tz)
        except Exception:
            dt_local = None

    comps = (ev.get("competitions") or [{}])[0]
    competitors = comps.get("competitors") or []
    tag = _espn_status_tag(ev)
    when_txt = dt_local.strftime("%a %b %d %I:%M %p %Z") if dt_local else date_raw[:10]

    if len(competitors) >= 2:
        team_a, team_b = competitors[0], competitors[1]
        name_a = (team_a.get("team") or {}).get("shortDisplayName") or (team_a.get("team") or {}).get("abbreviation") or "Team A"
        name_b = (team_b.get("team") or {}).get("shortDisplayName") or (team_b.get("team") or {}).get("abbreviation") or "Team B"
        score_a = (team_a.get("score") or {}).get("displayValue") if isinstance(team_a.get("score"), dict) else team_a.get("score")
        score_b = (team_b.get("score") or {}).get("displayValue") if isinstance(team_b.get("score"), dict) else team_b.get("score")
        if tag == "UPCOMING":
            return f"[{tag} {when_txt}] {name_b} at {name_a}", dt_local, tag
        return f"[{tag} {when_txt}] {name_b} {score_b or 0} at {name_a} {score_a or 0}", dt_local, tag
    return f"[{tag} {when_txt}] {ev.get('shortName') or ev.get('name') or 'Game'}", dt_local, tag


async def _get_espn_teams(sport: str, league: str, force_refresh: bool = False) -> List[Dict[str, Any]]:
    cache_key = (sport, league)
    cached = _ESPN_TEAMS_CACHE.get(cache_key)
    if not force_refresh and cached and (time.monotonic() - cached[0]) < _ESPN_TEAMS_TTL_SEC:
        return cached[1]
    teams_data = await _get_json(f"https://site.api.espn.com/apis/site/v2/sports/{sport}/{league}/teams")
    sports_list = ((teams_data or {}).get("sports") or [{}])
    leagues_list = (sports_list[0].get("leagues") or [{}]) if sports_list else [{}]
    teams = (leagues_list[0].get("teams") or []) if leagues_list else []
    if teams:
        _ESPN_TEAMS_CACHE[cache_key] = (time.monotonic(), teams)
    return teams


async def _fetch_espn_team_schedule(sport: str, league: str, team_query: str) -> List[Dict[str, Any]]:
    teams = await _get_espn_teams(sport, league)
    team_id = ""
    q_low = team_query.lower()
    for item in teams:
        t = (item or {}).get("team") or {}
        names = " ".join(str(t.get(k) or "") for k in ("displayName", "shortDisplayName", "name", "nickname", "abbreviation")).lower()
        if q_low in names or any(tok in names for tok in q_low.split() if len(tok) > 3):
            team_id = str(t.get("id") or "")
            if team_id:
                break
    if not team_id:
        return []
    sched = await _get_json(f"https://site.api.espn.com/apis/site/v2/sports/{sport}/{league}/teams/{team_id}/schedule")
    events = (sched or {}).get("events")
    if isinstance(events, list) and events:
        return events
    # Guardrail: refresh team list once if schedule came back empty
    refreshed = await _get_espn_teams(sport, league, force_refresh=True)
    for item in refreshed:
        t = (item or {}).get("team") or {}
        names = " ".join(str(t.get(k) or "") for k in ("displayName", "shortDisplayName", "name", "nickname", "abbreviation")).lower()
        if q_low in names or any(tok in names for tok in q_low.split() if len(tok) > 3):
            new_id = str(t.get("id") or "")
            if new_id and new_id != team_id:
                sched2 = await _get_json(f"https://site.api.espn.com/apis/site/v2/sports/{sport}/{league}/teams/{new_id}/schedule")
                events2 = (sched2 or {}).get("events")
                if isinstance(events2, list):
                    return events2
            break
    return events if isinstance(events, list) else []


async def _fetch_api_sports_nfl_fallback(team_name: str, intent: str, now_local: datetime) -> Optional[str]:
    if not API_SPORTS_KEY:
        return None
    season = now_local.year if now_local.month >= 8 else now_local.year - 1
    headers = {"x-apisports-key": API_SPORTS_KEY}
    teams_data = await _get_json(
        "https://v1.american-football.api-sports.io/teams",
        params={"search": team_name.split()[-1]},
        headers=headers,
    )
    resp_teams = (teams_data or {}).get("response") or []
    if not resp_teams:
        return None
    team_id = ((resp_teams[0] or {}).get("team") or {}).get("id")
    if not team_id:
        return None
    games_data = await _get_json(
        "https://v1.american-football.api-sports.io/games",
        params={"league": 1, "season": season, "team": team_id},
        headers=headers,
    )
    games = (games_data or {}).get("response") or []
    if not games:
        return None
    finished: List[Tuple[str, str]] = []
    upcoming: List[Tuple[str, str]] = []
    for g in games:
        status = ((g.get("game") or {}).get("status") or {}).get("short") or ""
        date_val = ((g.get("game") or {}).get("date") or {}).get("date") or ""
        teams = g.get("teams") or {}
        scores = g.get("scores") or {}
        home = (teams.get("home") or {}).get("name") or "Home"
        away = (teams.get("away") or {}).get("name") or "Away"
        hs = (scores.get("home") or {}).get("total")
        as_ = (scores.get("away") or {}).get("total")
        if status in ("FT", "AOT") and hs is not None and as_ is not None:
            finished.append((date_val, f"[FINAL {date_val}] {away} {as_} at {home} {hs}"))
        elif status in ("NS", "TBD"):
            upcoming.append((date_val, f"[UPCOMING {date_val}] {away} at {home}"))
    if intent in ("next_game", "tomorrow") or intent.startswith("weekday:"):
        if upcoming:
            upcoming.sort(key=lambda x: x[0])
            return upcoming[0][1]
    if finished:
        finished.sort(key=lambda x: x[0], reverse=True)
        return finished[0][1]
    return None


@app.post("/tools/get_sports_scores")
async def get_sports_scores(
    req: QueryRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    async def _impl(req) -> Dict[str, Any]:
        raw = (req.league or "").strip().lower()
        q_low = (req.query or req.league or "").strip().lower()
        now_local = _now_local(req.tz_name)
        intent = _detect_sports_intent(q_low)
    
        team_match: Optional[Tuple[str, str, str]] = None
        for alias, info in TEAM_ALIASES.items():
            if alias in q_low:
                team_match = info
                break
    
        if team_match:
            team_name, sport, league = team_match
        else:
            sport_path = next((val for key, val in ESPN_LEAGUES.items() if key in raw or key in q_low), ("football", "nfl"))
            sport, league = sport_path
            team_name = ""
    
        cache_key = f"{sport}:{league}:{team_name}:{intent}:{q_low}:{now_local.strftime('%Y-%m-%d')}"
        cached = _SPORTS_CACHE.get(cache_key)
        if cached and (time.monotonic() - cached[0]) < _SPORTS_CACHE_TTL_SEC:
            return {"league": league, "source": "cache", "summary": cached[1], "result": cached[1]}
    
        if team_name:
            events = await _fetch_espn_team_schedule(sport, league, team_name)
            parsed = [_format_espn_event(ev, req.tz_name) for ev in events]
    
            target_date = None
            if intent == "today":
                target_date = now_local.date()
            elif intent == "yesterday":
                target_date = (now_local - timedelta(days=1)).date()
            elif intent == "tomorrow":
                target_date = (now_local + timedelta(days=1)).date()
            elif intent.startswith("weekday:"):
                wd_idx = WEEKDAY_MAP[intent.split(":", 1)[1]]
                days_ahead = (wd_idx - now_local.weekday()) % 7
                target_date = (now_local + timedelta(days=days_ahead)).date()
    
            if target_date is not None:
                dated = [txt for txt, dt_local, _ in parsed if dt_local and dt_local.date() == target_date]
                if dated:
                    result = " | ".join(dated[:2])
                    _ttl_cache_set(_SPORTS_CACHE, cache_key, (time.monotonic(), result), _SPORTS_CACHE_MAX)
                    return {"league": league, "source": "ESPN", "summary": result, "result": result}
                upcoming_after = [(dt_local, txt) for txt, dt_local, tag in parsed if dt_local and tag == "UPCOMING" and dt_local >= now_local]
                upcoming_after.sort(key=lambda x: x[0])
                hint = f" Next game: {upcoming_after[0][1]}" if upcoming_after else ""
                result = f"No {team_name} game on {target_date.strftime('%A, %b %d')}.{hint}"
                _ttl_cache_set(_SPORTS_CACHE, cache_key, (time.monotonic(), result), _SPORTS_CACHE_MAX)
                return {"league": league, "source": "ESPN", "summary": result, "result": result}
    
            if intent == "next_game":
                upcoming_after = [(dt_local, txt) for txt, dt_local, tag in parsed if dt_local and tag == "UPCOMING" and dt_local >= now_local - timedelta(hours=4)]
                upcoming_after.sort(key=lambda x: x[0])
                if upcoming_after:
                    result = upcoming_after[0][1]
                    _ttl_cache_set(_SPORTS_CACHE, cache_key, (time.monotonic(), result), _SPORTS_CACHE_MAX)
                    return {"league": league, "source": "ESPN", "summary": result, "result": result}
    
            past = [(dt_local, txt) for txt, dt_local, tag in parsed if dt_local and tag == "FINAL"]
            past.sort(key=lambda x: x[0], reverse=True)
            if intent == "last_week":
                recent = [txt for dt_local, txt in past if dt_local >= now_local - timedelta(days=10)]
                if recent:
                    result = " | ".join(recent[:2])
                    _ttl_cache_set(_SPORTS_CACHE, cache_key, (time.monotonic(), result), _SPORTS_CACHE_MAX)
                    return {"league": league, "source": "ESPN", "summary": result, "result": result}
            if past:
                result = past[0][1]
                _ttl_cache_set(_SPORTS_CACHE, cache_key, (time.monotonic(), result), _SPORTS_CACHE_MAX)
                return {"league": league, "source": "ESPN", "summary": result, "result": result}
    
            api_fb = await _fetch_api_sports_nfl_fallback(team_name, intent, now_local)
            if api_fb:
                _ttl_cache_set(_SPORTS_CACHE, cache_key, (time.monotonic(), api_fb), _SPORTS_CACHE_MAX)
                return {"league": league, "source": "API-SPORTS", "summary": api_fb, "result": api_fb}
    
        dates_to_check = (
            [(now_local - timedelta(days=1)).strftime("%Y%m%d")]
            if intent == "yesterday"
            else ([(now_local + timedelta(days=1)).strftime("%Y%m%d")] if intent == "tomorrow" else [now_local.strftime("%Y%m%d")])
        )
        collected: List[str] = []
        for d_str in dates_to_check:
            data = await _get_json(f"https://site.api.espn.com/apis/site/v2/sports/{sport}/{league}/scoreboard", params={"dates": d_str})
            events = (data or {}).get("events") if isinstance(data, dict) else None
            if isinstance(events, list):
                for ev in events:
                    collected.append(_format_espn_event(ev, req.tz_name)[0])
        if collected:
            summary = f"{league.upper()} scores:\n" + "\n".join(f"- {ln}" for ln in collected[:10])
            _ttl_cache_set(_SPORTS_CACHE, cache_key, (time.monotonic(), summary), _SPORTS_CACHE_MAX)
            return {"league": league, "source": "ESPN", "scores": collected[:10], "summary": summary, "result": summary}
    
        _, rss_items = await _fetch_feeds_merged(SPORTS_RSS_FEEDS, per_feed=5, total_limit=15)
        if rss_items:
            match_terms = [t for t in (team_name or req.query or league).lower().split() if len(t) > 2]
            matched_rss = [
                it for it in rss_items
                if any(term in f"{it.get('title', '')} {it.get('summary', '')}".lower() for term in match_terms)
            ]
            if matched_rss:
                summary = "\n".join(f"- {it['title']}: {it.get('summary', '')}" for it in matched_rss[:4])
                _ttl_cache_set(_SPORTS_CACHE, cache_key, (time.monotonic(), summary), _SPORTS_CACHE_MAX)
                return {"league": league, "source": "Sports RSS", "summary": summary, "result": summary}
    
        date_hint = now_local.strftime("%B %d %Y")
        target_label = team_name or req.query or league
        score_query = (
            f"{target_label} next game schedule {date_hint}"
            if intent in ("next_game", "tomorrow")
            else f"{target_label} final score {date_hint}"
        )
        fb = await search_chain(score_query, limit=4)
        if fb:
            summary = "\n".join(f"- {r['title']}: {r['snippet']}" for r in fb)
            _ttl_cache_set(_SPORTS_CACHE, cache_key, (time.monotonic(), summary), _SPORTS_CACHE_MAX)
            return {"league": league, "source": fb[0]["source"], "summary": summary, "result": summary}
    
        if cached and (time.monotonic() - cached[0]) < _SPORTS_STALE_TTL_SEC:
            stale_msg = f"(Last cached result) {cached[1]}"
            return {"league": league, "source": "stale_cache", "summary": stale_msg, "result": stale_msg}
    
        msg = f"No {league.upper()} scores or schedule found for that timeframe."
        return {"league": league, "summary": msg, "result": msg}
    return await _run_with_budget(_impl(req), FAST_ROUTE_TIMEOUT_SEC, 'get_sports_scores', {"summary": "Sports lookup timed out.", "result": "Sports lookup timed out."})


@app.post("/tools/get_price")
async def get_price(
    req: QueryRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    async def _impl(req) -> Dict[str, Any]:
        item = (req.query or "").strip()
        if not item:
            msg = "Tell me which product, grocery item, or vehicle you want the price for."
            return {"summary": msg, "result": msg}
        ql = item.lower()
        if any(k in ql for k in ("toyota", "honda", "ford", "chevy", "chevrolet", "tesla", "bmw", "car", "truck", "suv", "sedan", "86", "camry", "civic")):
            search_q = f"{item} MSRP starting price USD 2026"
        elif any(k in ql for k in ("pound", "lb", "gallon", "dozen", "carrot", "milk", "egg", "bread", "apple", "banana", "beef", "chicken", "grocery")):
            search_q = f"average US retail price of {item} today"
        else:
            search_q = f"{item} current price USD"
        hits = await search_chain(search_q, limit=5)
        if hits:
            summary = "\n".join(f"- {h['title']}: {h['snippet']}" for h in hits[:4])
            return {"item": item, "source": hits[0]["source"], "results": hits, "summary": summary, "result": summary}
        msg = f"Couldn't find current pricing for '{item}' right now."
        return {"item": item, "summary": msg, "result": msg}
    return await _run_with_budget(_impl(req), RESEARCH_ROUTE_TIMEOUT_SEC, 'get_price', {"summary": "Price lookup timed out.", "result": "Price lookup timed out."})


CURRENCY_WORDS = {
    "dollar": "USD", "usd": "USD", "us dollar": "USD", "euro": "EUR", "euros": "EUR", "eur": "EUR",
    "yen": "JPY", "japanese yen": "JPY", "jpy": "JPY", "pound": "GBP", "british pound": "GBP", "gbp": "GBP",
    "cad": "CAD", "canadian dollar": "CAD", "aud": "AUD", "australian dollar": "AUD",
    "chf": "CHF", "franc": "CHF", "cny": "CNY", "yuan": "CNY", "mxn": "MXN", "peso": "MXN",
}


def _detect_pair(query: str, base: Optional[str], quote: Optional[str]) -> Tuple[str, str]:
    if base and quote:
        return base.strip().upper(), quote.strip().upper()
    ql = (query or "").lower()
    found: List[str] = []
    for word, code in CURRENCY_WORDS.items():
        if re.search(rf" {re.escape(word)} ", ql) and code not in found:
            found.append(code)
    if len(found) >= 2:
        return found[0], found[1]
    if len(found) == 1:
        return found[0], "EUR" if found[0] == "USD" else "USD"
    return "USD", "EUR"


@app.post("/tools/get_fx")
async def get_fx(
    req: QueryRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    async def _impl(req) -> Dict[str, Any]:
        base_code, quote_code = _detect_pair(req.query, req.base, req.quote)
        if base_code == quote_code:
            msg = f"1 {base_code} is 1.0 {quote_code}."
            return {"base": base_code, "quote": quote_code, "rate": 1.0, "summary": msg, "result": msg}
        v2 = await _get_json(f"https://api.frankfurter.dev/v2/rate/{base_code.lower()}/{quote_code.lower()}")
        if isinstance(v2, dict) and v2.get("rate") is not None:
            rate = float(v2["rate"])
            dt = v2.get("date", _now_local().strftime("%Y-%m-%d"))
            msg = f"1 {base_code} is {rate} {quote_code} (as of {dt})."
            return {"base": base_code, "quote": quote_code, "rate": rate, "date": dt, "source": "Frankfurter v2", "summary": msg, "result": msg}
        er = await _get_json(f"https://open.er-api.com/v6/latest/{base_code}")
        if isinstance(er, dict) and isinstance(er.get("rates"), dict) and quote_code in er["rates"]:
            rate = float(er["rates"][quote_code])
            msg = f"1 {base_code} is {rate} {quote_code}."
            return {"base": base_code, "quote": quote_code, "rate": rate, "source": "OpenER-API", "summary": msg, "result": msg}
        msg = f"Couldn't pull the rate for {base_code} to {quote_code}."
        return {"base": base_code, "quote": quote_code, "summary": msg, "result": msg}
    return await _run_with_budget(_impl(req), FAST_ROUTE_TIMEOUT_SEC, 'get_fx', {"summary": "FX lookup timed out.", "result": "FX lookup timed out."})


@app.post("/tools/get_holidays")
async def get_holidays(
    req: QueryRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    async def _impl(req) -> Dict[str, Any]:
        country = (req.country_code or "US").strip().upper()
        year = req.year or _now_local().year
        data = await _get_json(f"https://nagerholidays.com/api/v4/Holidays/{country}/{year}")
        if isinstance(data, list) and data:
            holidays = [{"date": h.get("date"), "name": h.get("name"), "types": h.get("holidayTypes", [])} for h in data]
            summary = f"{country} holidays in {year}:\n" + "\n".join(f"- {h['date']}: {h['name']}" for h in holidays[:12])
            return {"country": country, "year": year, "source": "Nager.Date v4", "holidays": holidays, "summary": summary, "result": summary}
        msg = f"No holiday dates found for {country} in {year}."
        return {"country": country, "year": year, "holidays": [], "summary": msg, "result": msg}
    return await _run_with_budget(_impl(req), RESEARCH_ROUTE_TIMEOUT_SEC, 'get_holidays', {"holidays": [], "summary": "Holiday lookup timed out.", "result": "Holiday lookup timed out."})


@app.post("/tools/get_earthquakes")
async def get_earthquakes(
    req: QueryRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    async def _impl(req) -> Dict[str, Any]:
        days = req.days if req.days and req.days > 0 else 7
        min_mag = req.min_magnitude if req.min_magnitude is not None else 2.5
        now_utc = datetime.now(timezone.utc)
        start_iso = (now_utc - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%S")
        params: Dict[str, Any] = {"format": "geojson", "starttime": start_iso, "minmagnitude": min_mag, "orderby": "time", "limit": 10}
        loc_text = (req.location or req.query or "").strip().lower()
        if "california" in loc_text or "ca" in loc_text.split():
            params.update({"minlatitude": 32.5, "maxlatitude": 42.0, "minlongitude": -124.5, "maxlongitude": -114.0})
        geo = await _get_json("https://earthquake.usgs.gov/fdsnws/event/1/query", params=params)
        if isinstance(geo, dict) and isinstance(geo.get("features"), list) and geo["features"]:
            quakes = []
            for feat in geo["features"][:6]:
                props = feat.get("properties", {})
                geom = feat.get("geometry", {}).get("coordinates", [None, None, None])
                quakes.append({"magnitude": props.get("mag"), "place": props.get("place", "Unknown location"), "time": _format_ts(props.get("time"), req.tz_name or "America/Los_Angeles"), "depth_km": geom[2] if len(geom) >= 3 else None})
            summary = "Recent earthquakes:\n" + "\n".join(f"- M{q['magnitude']} — {q['place']} ({q['time']})" for q in quakes)
            return {"source": "USGS", "earthquakes": quakes, "summary": summary, "result": summary}
        fb = await search_chain(f"recent earthquakes {req.location or req.query or 'worldwide'}", limit=4)
        if fb:
            summary = "\n".join(f"- {r['title']}: {r['snippet']}" for r in fb)
            return {"source": fb[0]["source"], "results": fb, "summary": summary, "result": summary}
        msg = "No recent quakes matched that."
        return {"earthquakes": [], "summary": msg, "result": msg}
    return await _run_with_budget(_impl(req), RESEARCH_ROUTE_TIMEOUT_SEC, 'get_earthquakes', {"earthquakes": [], "summary": "Earthquake lookup timed out.", "result": "Earthquake lookup timed out."})


EMAIL_REGEX = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
PHONE_REGEX = re.compile(r"(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}")
STREET_ADDR_REGEX = re.compile(
    r"\b\d{1,6}\s+(?:[NSEW]\.?\s+)?[A-Za-z0-9][A-Za-z0-9\.\'\s\-]{1,42}?"
    r"\s+(?:St|Street|Ave|Avenue|Rd|Road|Blvd|Boulevard|Dr|Drive|Ln|Lane|Ct|Court|Way|Hwy|Highway|Pkwy|Parkway|Pl|Place|Cir|Circle|Ter|Terrace|Sq|Square|Loop|Pike|Route|Rte|Ste|Suite)\.?"
    r"(?:\s*(?:#|Ste\.?|Suite|Unit|Apt\.?)\s*[A-Za-z0-9\-]+)?"
    r"(?:,\s*[A-Za-z\.\s]{2,30})?"
    r"(?:,\s*[A-Z]{2}(?:\s+\d{5}(?:-\d{4})?)?)?",
    re.I,
)
FULL_US_ADDR_REGEX = re.compile(
    r"\b\d{1,6}\s+(?:[NSEW]\.?\s+)?[A-Za-z0-9][A-Za-z0-9\.\'\s\-]{1,42}?"
    r"\s+(?:St|Street|Ave|Avenue|Rd|Road|Blvd|Boulevard|Dr|Drive|Ln|Lane|Ct|Court|Way|Hwy|Highway|Pkwy|Parkway|Pl|Place|Cir|Circle|Ter|Terrace|Sq|Square|Loop|Pike|Route|Rte|Ste|Suite)\.?"
    r"(?:\s*(?:#|Ste\.?|Suite|Unit|Apt\.?)\s*[A-Za-z0-9\-]+)?"
    r",\s*[A-Za-z\.\s]{2,30},\s*[A-Z]{2}(?:\s+\d{5}(?:-\d{4})?)?",
    re.I,
)


def _business_query_variants(query: str) -> List[str]:
    q = (query or "").strip()
    variants = [q] if q else []
    ql = q.lower()
    if "millersberg" in ql:
        variants.append(re.sub(r"millersberg", "Millersburg", q, flags=re.I))
    elif "millersburg" in ql:
        variants.append(re.sub(r"millersburg", "Millersberg", q, flags=re.I))
    deduped: List[str] = []
    for v in variants:
        if v and v not in deduped:
            deduped.append(v)
    return deduped


def _has_street_number(addr: str) -> bool:
    return bool(re.match(r"^\s*\d{1,6}\s+\S+", (addr or "").strip()))


def _format_photon_address(props: Dict[str, Any]) -> str:
    street_parts = [str(props.get("housenumber") or "").strip(), str(props.get("street") or "").strip()]
    street = " ".join(p for p in street_parts if p).strip()
    city = str(props.get("city") or props.get("town") or props.get("village") or "").strip()
    state = str(props.get("state") or "").strip()
    postcode = str(props.get("postcode") or "").strip()
    city_state = ", ".join(p for p in [city, state] if p).strip()
    if postcode:
        city_state = f"{city_state} {postcode}".strip() if city_state else postcode
    parts = [p for p in [street, city_state] if p]
    if parts:
        return ", ".join(parts)
    name = str(props.get("name") or "").strip()
    return ", ".join(p for p in [name, city, state, postcode] if p)


async def _lookup_nominatim(query: str) -> Dict[str, str]:
    osm = await _get_json(
        "https://nominatim.openstreetmap.org/search",
        params={"q": query, "format": "jsonv2", "addressdetails": 1, "extratags": 1, "limit": 3},
        timeout=TIMEOUT_SEC,
    )
    if isinstance(osm, list) and osm:
        top = osm[0]
        extratags = top.get("extratags") or {}
        return {
            "address": str(top.get("display_name") or "").strip(),
            "phone": str(extratags.get("phone") or extratags.get("contact:phone") or "").strip(),
            "email": str(extratags.get("email") or extratags.get("contact:email") or "").strip(),
            "website": str(extratags.get("website") or extratags.get("contact:website") or "").strip(),
            "source": "Nominatim",
        }
    return {}


async def _lookup_photon(query: str) -> Dict[str, str]:
    data = await _get_json(
        "https://photon.komoot.io/api/",
        params={"q": query, "limit": 3, "lang": "en"},
        timeout=TIMEOUT_SEC,
    )
    features = (data or {}).get("features") if isinstance(data, dict) else None
    if isinstance(features, list) and features:
        for feat in features:
            props = (feat or {}).get("properties") or {}
            addr = _format_photon_address(props)
            if addr:
                return {"address": addr, "source": "Photon"}
    return {}


async def _lookup_census(query: str) -> Dict[str, str]:
    data = await _get_json(
        "https://geocoding.geo.census.gov/geocoder/locations/onelineaddress",
        params={"address": query, "benchmark": "Public_AR_Current", "format": "json"},
        timeout=TIMEOUT_SEC,
    )
    matches = (((data or {}).get("result") or {}).get("addressMatches") if isinstance(data, dict) else None)
    if isinstance(matches, list) and matches:
        matched_addr = str((matches[0] or {}).get("matchedAddress") or "").strip()
        if matched_addr:
            return {"address": matched_addr, "source": "US Census Geocoder"}
    return {}


async def _lookup_open_meteo_place(query: str) -> Dict[str, str]:
    data = await _get_json(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": query, "count": 1, "language": "en", "format": "json"},
        timeout=TIMEOUT_SEC,
    )
    results = (data or {}).get("results") if isinstance(data, dict) else None
    if isinstance(results, list) and results:
        top = results[0] or {}
        label = ", ".join(p for p in [top.get("name"), top.get("admin1"), top.get("country")] if p)
        if label:
            return {"address": label, "source": "Open-Meteo Geocoding"}
    return {}


def _extract_address_from_snippets(results: List[Dict[str, str]]) -> str:
    for regex in (FULL_US_ADDR_REGEX, STREET_ADDR_REGEX):
        for r in results:
            blob = f"{r.get('title', '')} {r.get('snippet', '')}"
            for m in regex.finditer(blob):
                candidate = re.sub(r"\s+", " ", m.group(0)).strip(" ,.-")
                if len(candidate) >= 12 and any(ch.isalpha() for ch in candidate):
                    return candidate
    return ""


@app.post("/tools/lookup_business")
async def lookup_business(
    req: QueryRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    async def _impl(req) -> Dict[str, Any]:
        target = (req.query or "").strip()
        if not target:
            msg = "Give me the name of the business or agency."
            return {"summary": msg, "result": msg}
    
        variants = _business_query_variants(target)
        primary_q = variants[0]
        alt_q = variants[1] if len(variants) > 1 else ""
    
        # Single Nominatim call per request to stay within rate limits; Photon gets variants
        tasks: List[Any] = [
            _lookup_nominatim(primary_q),
            _lookup_photon(primary_q),
            _lookup_census(primary_q),
            _lookup_open_meteo_place(primary_q),
        ]
        if alt_q:
            tasks.append(_lookup_photon(alt_q))
    
        gathered = await asyncio.gather(*tasks, return_exceptions=True)
    
        nom_res = gathered[0] if isinstance(gathered[0], dict) else {}
        photon_res = gathered[1] if isinstance(gathered[1], dict) else {}
        census_res = gathered[2] if isinstance(gathered[2], dict) else {}
        om_res = gathered[3] if isinstance(gathered[3], dict) else {}
        alt_photon = gathered[4] if alt_q and len(gathered) > 4 and isinstance(gathered[4], dict) else {}
        search_results: List[Dict[str, str]] = []
    
        sources_used: List[str] = []
        address = phone = email = website = ""
    
        # Prefer structured hits that include a street number first
        ordered_hits = [nom_res, photon_res, alt_photon, census_res, om_res]
        for hit in ordered_hits:
            if not hit:
                continue
            cand_addr = hit.get("address") or ""
            if cand_addr and (_has_street_number(cand_addr) or not address):
                address = cand_addr
                if hit.get("source") and hit["source"] not in sources_used:
                    sources_used.append(hit["source"])
            if not phone and hit.get("phone"):
                phone = hit["phone"]
            if not email and hit.get("email"):
                email = hit["email"]
            if not website and hit.get("website"):
                website = hit["website"]
    
        if not (address and _has_street_number(address) and phone):
            fb_hits = await search_chain(f"{primary_q} street address phone number", limit=5)
            if isinstance(fb_hits, list):
                search_results = fb_hits
    
        found_emails: List[str] = [email] if email else []
        for r in search_results:
            blob = f"{r.get('title', '')} {r.get('snippet', '')}"
            for match in EMAIL_REGEX.findall(blob):
                if not match.lower().endswith((".png", ".jpg", ".jpeg", ".gif", ".webp")) and match not in found_emails:
                    found_emails.append(match)
            if not phone:
                pm = PHONE_REGEX.search(blob)
                if pm:
                    phone = pm.group(0)
            if not website and r.get("url"):
                website = str(r.get("url") or "").strip()
    
        snippet_addr = _extract_address_from_snippets(search_results) if search_results else ""
        if snippet_addr and (not address or not _has_street_number(address)):
            address = snippet_addr
            src = str((search_results[0] or {}).get("source") or "web_search")
            if src not in sources_used:
                sources_used.append(src)
    
        print(f"[lookup_business] query={target!r} addr={address!r} phone={phone!r} sources={sources_used}", flush=True)
    
        parts = [f"Name: {target}"]
        if address:
            parts.append(f"Address: {address}")
        else:
            parts.append("Address: not found in current lookup sources")
        if phone:
            parts.append(f"Phone: {phone}")
        if found_emails:
            parts.append(f"Email: {', '.join(found_emails[:3])}")
        if website:
            parts.append(f"Website: {website}")
        if sources_used:
            parts.append(f"Sources: {', '.join(sources_used)}")
    
        summary = "\n".join(parts)
        return {
            "query": target,
            "address": address,
            "phone": phone,
            "emails": found_emails[:3],
            "website": website,
            "sources": sources_used,
            "summary": summary,
            "result": summary,
        }
    return await _run_with_budget(_impl(req), RESEARCH_ROUTE_TIMEOUT_SEC, 'lookup_business', {"summary": "Business lookup timed out.", "result": "Business lookup timed out."})


@app.post("/tools/lookup_media")
async def lookup_media(
    req: QueryRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    async def _impl(req) -> Dict[str, Any]:
        q = (req.query or "").strip()
        if not q:
            msg = "Give me the band, song, album, or movie."
            return {"summary": msg, "result": msg}
        ql = q.lower()
        is_music = any(k in ql for k in ("album", "song", "songs", "tracklist", "band", "singer", "artist", "discography"))
        is_movie = any(k in ql for k in ("movie", "film", "actress", "actor", "cast", "character", "director", "scene"))
        if is_music and not is_movie:
            mb = await _get_json("https://musicbrainz.org/ws/2/release-group", params={"query": q, "fmt": "json", "limit": 5})
            if isinstance(mb, dict) and isinstance(mb.get("release-groups"), list) and mb["release-groups"]:
                lines = [f"- {rg.get('title', '')} ({rg.get('first-release-date') or 'n/a'}) by {', '.join(ac.get('name', '') for ac in rg.get('artist-credit', []) if isinstance(ac, dict) and ac.get('name')) or q}" for rg in mb["release-groups"][:5]]
                summary = "\n".join(lines)
                return {"source": "MusicBrainz", "summary": summary, "result": summary}
        if is_movie and TMDB_API_KEY:
            cleaned_q = re.sub(r" (movie|film|who is the actress in|who played|character) ", "", q, flags=re.I).strip() or q
            tmdb = await _get_json("https://api.themoviedb.org/3/search/movie", params={"api_key": TMDB_API_KEY, "query": cleaned_q})
            if isinstance(tmdb, dict) and isinstance(tmdb.get("results"), list) and tmdb["results"]:
                m0 = tmdb["results"][0]
                summary = f"{m0.get('title')} ({m0.get('release_date', '')[:4]}): {m0.get('overview', '')}"
                return {"source": "TMDB", "summary": summary, "result": summary}
        if is_movie and OMDB_API_KEY:
            cleaned_q = re.sub(r" (movie|film|who is the actress in|who played|character) ", "", q, flags=re.I).strip() or q
            omdb = await _get_json("https://www.omdbapi.com/", params={"apikey": OMDB_API_KEY, "t": cleaned_q})
            if isinstance(omdb, dict) and omdb.get("Response") == "True":
                summary = f"{omdb.get('Title')} ({omdb.get('Year')}): {omdb.get('Plot', '')}"
                return {"source": "OMDb", "summary": summary, "result": summary}
        fb = await search_chain(q, limit=4)
        if fb:
            summary = "\n".join(f"- {r['title']}: {r['snippet']}" for r in fb)
            return {"source": fb[0]["source"], "summary": summary, "result": summary}
        msg = f"Couldn't find media info for '{q}'."
        return {"summary": msg, "result": msg}
    return await _run_with_budget(_impl(req), RESEARCH_ROUTE_TIMEOUT_SEC, 'lookup_media', {"summary": "Media lookup timed out.", "result": "Media lookup timed out."})


def _haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r_miles = 3958.7613
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r_miles * math.asin(math.sqrt(a))


def _format_duration(seconds: float) -> str:
    total_mins = int(round(seconds / 60.0))
    hours, mins = total_mins // 60, total_mins % 60
    return f"{hours} hr {mins} min" if hours else f"{mins} min"


async def _geocode_city(place: str) -> Optional[Tuple[float, float, str]]:
    norm_key = re.sub(r"\s+", " ", (place or "").strip().lower())
    if not norm_key:
        return None
    cached = _GEO_CACHE.get(norm_key)
    if cached and (time.monotonic() - cached[0]) < _GEO_CACHE_TTL_SEC:
        return cached[1]

    # 1. Primary: Nominatim (OpenStreetMap)
    res = await _get_json("https://nominatim.openstreetmap.org/search", params={"q": place, "format": "jsonv2", "limit": 1})
    if isinstance(res, list) and res:
        top = res[0]
        try:
            coords = (float(top["lat"]), float(top["lon"]), top.get("display_name", place))
            _ttl_cache_set(_GEO_CACHE, norm_key, (time.monotonic(), coords), _GEO_CACHE_MAX)
            return coords
        except Exception:
            pass
    # 2. Free no-key backup: Open-Meteo Geocoding API
    om_geo = await _get_json(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": place, "count": 1, "language": "en", "format": "json"},
    )
    if isinstance(om_geo, dict) and isinstance(om_geo.get("results"), list) and om_geo["results"]:
        top = om_geo["results"][0]
        try:
            label = ", ".join(p for p in [top.get("name"), top.get("admin1"), top.get("country")] if p)
            coords = (float(top["latitude"]), float(top["longitude"]), label or place)
            _ttl_cache_set(_GEO_CACHE, norm_key, (time.monotonic(), coords), _GEO_CACHE_MAX)
            return coords
        except Exception:
            pass
    return None


@app.post("/tools/get_distance")
async def get_distance(
    req: QueryRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    async def _impl(req) -> Dict[str, Any]:
        origin, dest = (req.origin or "").strip(), (req.destination or "").strip()
        if not origin or not dest:
            m = re.search(r"(?:from|between)\s+(.+?)\s+(?:to|and)\s+(.+?)(?:\?|$|by )", req.query or "", flags=re.I)
            if m:
                origin, dest = m.group(1).strip(), m.group(2).strip()
        if not origin or not dest:
            msg = "Need both a starting point and a destination."
            return {"summary": msg, "result": msg}
        g1, g2 = await asyncio.gather(_geocode_city(origin), _geocode_city(dest))
        if g1 and g2:
            straight_miles = round(_haversine_miles(g1[0], g1[1], g2[0], g2[1]), 1)
            flight_str = _format_duration((straight_miles / 520.0) * 3600.0 + 1800.0)
            parts = [f"Straight-line distance from {origin} to {dest} is about {straight_miles:,.1f} miles (estimated flight time: {flight_str})."]
            route = await _get_json(f"https://router.project-osrm.org/route/v1/driving/{g1[1]},{g1[0]};{g2[1]},{g2[0]}", params={"overview": "false"})
            if isinstance(route, dict) and isinstance(route.get("routes"), list) and route["routes"]:
                r0 = route["routes"][0]
                drive_miles = round(float(r0.get("distance", 0.0)) / 1609.344, 1)
                parts.append(f"Driving distance is about {drive_miles:,.1f} miles ({_format_duration(float(r0.get('duration', 0.0)))}).")
            msg = " ".join(parts)
            return {"summary": msg, "result": msg}
        fb = await search_chain(f"distance and travel time from {origin} to {dest}", limit=3)
        if fb:
            summary = "\n".join(f"- {r['title']}: {r['snippet']}" for r in fb)
            return {"summary": summary, "result": summary}
        msg = f"Couldn't figure out the distance between {origin} and {dest}."
        return {"summary": msg, "result": msg}
    return await _run_with_budget(_impl(req), RESEARCH_ROUTE_TIMEOUT_SEC, 'get_distance', {"summary": "Distance lookup timed out.", "result": "Distance lookup timed out."})


@app.post("/tools/lookup_medication")
async def lookup_medication(
    req: QueryRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    async def _impl(req) -> Dict[str, Any]:
        drug = (req.query or "").strip()
        if not drug:
            msg = "Which medication are you asking about?"
            return {"summary": msg, "result": msg}
        cleaned = (
            re.sub(
                r" (medication|drug|medicine|pill|side effects|dosage|uses|for|what is) ",
                "",
                drug,
                flags=re.I,
            ).strip()
            or drug
        )
        fda = await _get_json(
            "https://api.fda.gov/drug/label.json",
            params={
                "search": f'openfda.brand_name:"{cleaned}" OR openfda.generic_name:"{cleaned}"',
                "limit": 1,
            },
        )
        if isinstance(fda, dict) and isinstance(fda.get("results"), list) and fda["results"]:
            item = fda["results"][0]
            openfda = item.get("openfda", {})
            brand = ", ".join(openfda.get("brand_name", [])[:2]) or cleaned
            indications = _clean_html(" ".join(item.get("indications_and_usage", [])))[:300]
            warnings = _clean_html(
                " ".join(item.get("warnings_and_precautions", item.get("warnings", [])))
            )[:240]
            parts = [f"{brand}:"]
            if indications:
                parts.append(f"Uses: {indications}")
            if warnings:
                parts.append(f"Warnings: {warnings}")
            summary = " ".join(parts)
            return {"source": "openFDA", "summary": summary, "result": summary}
        fb = await search_chain(f"{cleaned} medication uses side effects", limit=3)
        if fb:
            summary = "\n".join(f"- {r['title']}: {r['snippet']}" for r in fb)
            return {"source": fb[0]["source"], "summary": summary, "result": summary}
        msg = f"No label info turned up for '{cleaned}'."
        return {"summary": msg, "result": msg}
    return await _run_with_budget(_impl(req), RESEARCH_ROUTE_TIMEOUT_SEC, 'lookup_medication', {"summary": "Medication lookup timed out.", "result": "Medication lookup timed out."})




@app.post("/tools/read_email_full")
async def read_email_full(
    req: EmailReadFullRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    msg_id = (req.message_id or "").strip()
    if not msg_id:
        return {"error": "Missing message_id", "result": "Need a message_id to read the full email."}
    try:
        detail, derr = await asyncio.wait_for(
            _gmail_request("GET", f"/messages/{msg_id}", params={"format": "full"}),
            timeout=10.0,
        )
    except asyncio.TimeoutError:
        return {"error": "timeout", "result": "Reading that email timed out."}
    if derr or not isinstance(detail, dict):
        return {"error": derr or "not found", "result": f"Couldn't read full email: {derr or 'not found'}"}
    headers = (detail.get("payload") or {}).get("headers") or []
    subject = _extract_header(headers, "Subject") or "(no subject)"
    sender = _extract_header(headers, "From") or "(unknown sender)"
    date_str = _extract_header(headers, "Date") or ""
    snippet = (detail.get("snippet") or "").strip()
    body_text = (_extract_message_body(detail.get("payload") or {}) or snippet).strip()[:4000]
    return {
        "id": msg_id,
        "thread_id": detail.get("threadId", ""),
        "from": sender,
        "subject": subject,
        "date": date_str,
        "snippet": snippet,
        "body": body_text,
        "result": f"From {sender} on {date_str}. Subject: {subject}. {body_text}",
    }


@app.post("/tools/reply_email")
async def reply_email(
    req: EmailReplyRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    if not req.confirmed:
        return {"error": "confirmation_required", "result": "Please confirm the recipient, subject, and message body before sending."}
    to_addr = (req.to or "").strip()
    subject = (req.subject or "").strip() or "(no subject)"
    body = req.body or ""
    if not to_addr:
        return {"error": "Missing recipient", "result": "Need a recipient email address to send a reply."}
    msg = EmailMessage()
    msg["To"] = to_addr
    msg["Subject"] = subject
    msg.set_content(body)
    raw_b64 = base64.urlsafe_b64encode(msg.as_bytes()).decode("utf-8")
    payload: Dict[str, Any] = {"raw": raw_b64}
    if req.thread_id:
        payload["threadId"] = req.thread_id
    try:
        data, err = await asyncio.wait_for(
            _gmail_request("POST", "/messages/send", json_body=payload),
            timeout=10.0,
        )
    except asyncio.TimeoutError:
        return {"error": "timeout", "result": "Sending the reply timed out."}
    if err:
        return {"error": err, "result": f"Couldn't send reply: {err}"}
    sent_id = (data or {}).get("id", "")
    return {
        "verified": True,
        "id": sent_id,
        "thread_id": (data or {}).get("threadId", req.thread_id or ""),
        "result": f"Verified: your reply email to {to_addr} with subject '{subject}' has been sent.",
    }


async def _empty_gmail_label(label_id: str, label_name: str) -> Dict[str, Any]:
    deleted_count = 0
    page_token: Optional[str] = None
    while True:
        params: Dict[str, Any] = {"labelIds": [label_id], "maxResults": 100, "includeSpamTrash": True}
        if page_token:
            params["pageToken"] = page_token
        data, err = await _gmail_request("GET", "/messages", params=params)
        if err:
            return {"error": err, "result": f"Couldn't list {label_name}: {err}"}
        refs = (data or {}).get("messages") or []
        ids = [r.get("id") for r in refs if r.get("id")]
        if ids:
            _, berr = await _gmail_request("POST", "/messages/batchDelete", json_body={"ids": ids})
            if berr:
                return {"error": berr, "result": f"Couldn't empty {label_name}: {berr}"}
            deleted_count += len(ids)
        page_token = (data or {}).get("nextPageToken")
        if not page_token:
            break
    return {
        "emptied": True,
        "deleted_count": deleted_count,
        "result": f"{label_name} emptied. Permanently removed {deleted_count} message(s).",
    }


@app.post("/tools/empty_trash")
async def empty_trash(
    req: EmailEmptyFolderRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    if not req.confirmed:
        return {"error": "confirmation_required", "result": "Please confirm that you want to permanently empty the trash."}
    try:
        return await asyncio.wait_for(_empty_gmail_label("TRASH", "Trash"), timeout=15.0)
    except asyncio.TimeoutError:
        return {"error": "timeout", "result": "Emptying the trash timed out."}


@app.post("/tools/empty_spam")
async def empty_spam(
    req: EmailEmptyFolderRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    if not req.confirmed:
        return {"error": "confirmation_required", "result": "Please confirm that you want to permanently empty the spam folder."}
    try:
        return await asyncio.wait_for(_empty_gmail_label("SPAM", "Spam folder"), timeout=15.0)
    except asyncio.TimeoutError:
        return {"error": "timeout", "result": "Emptying the spam folder timed out."}


@app.get("/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "default_timezone": DEFAULT_TZ_NAME,
        "routes": [
            "/tools/get_quote", "/tools/get_weather", "/tools/log_call", "/tools/get_usage",
            "/tools/get_time", "/tools/convert_units", "/tools/web_search", "/tools/read_article",
            "/tools/get_news", "/tools/get_sports_scores", "/tools/get_price", "/tools/get_fx",
            "/tools/get_holidays", "/tools/get_earthquakes", "/tools/lookup_business",
            "/tools/lookup_media", "/tools/get_distance", "/tools/lookup_medication",
        ],
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
