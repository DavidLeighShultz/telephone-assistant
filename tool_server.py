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

_http_client: Optional[httpx.AsyncClient] = None

_SPORTS_CACHE: Dict[str, Tuple[float, str]] = {}
_SPORTS_CACHE_TTL_SEC = 90.0
_SPORTS_STALE_TTL_SEC = 43200.0
_SPORTS_CACHE_MAX = 256

_GEO_CACHE: Dict[str, Tuple[float, Tuple[float, float, str]]] = {}
_GEO_CACHE_TTL_SEC = 21600.0
_GEO_CACHE_MAX = 512

_ESPN_TEAMS_CACHE: Dict[Tuple[str, str], Tuple[float, List[Dict[str, Any]]]] = {}
_ESPN_TEAMS_TTL_SEC = 86400.0

_RSS_CACHE: Dict[str, Tuple[float, str, List[Dict[str, str]]]] = {}
_RSS_CACHE_TTL_SEC = 90.0
_RSS_CACHE_MAX = 128

_SEARCH_CACHE: Dict[Tuple[str, int], Tuple[float, List[Dict[str, str]]]] = {}
_SEARCH_CACHE_TTL_SEC = 300.0
_SEARCH_CACHE_MAX = 128

_QUOTE_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_QUOTE_CACHE_TTL_SEC = 45.0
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
    cleaned = re.sub(r"<(script|style|noscript)[^>]*>.*?</>", " ", text or "", flags=re.S | re.I)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = unescape(cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _extract_article_text(html: str, max_chars: int = 3500) -> str:
    if not html:
        return ""
    body = re.sub(
        r"<(script|style|noscript|nav|header|footer|aside)[^>]*>.*?</>",
        " ",
        html,
        flags=re.S | re.I,
    )
    chunks: List[str] = []
    for match in re.finditer(r"<(h[1-4]|li|tr|p)[^>]*>(.*?)</>", body, flags=re.S | re.I):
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


@app.post("/tools/get_quote")
async def get_quote(
    req: QuoteRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    raw_sym = (req.symbol or "").strip().upper()
    if not raw_sym:
        return {"result": "Need a ticker or crypto symbol for that."}
    q_cached = _QUOTE_CACHE.get(raw_sym)
    if q_cached and (time.monotonic() - q_cached[0]) < _QUOTE_CACHE_TTL_SEC:
        return q_cached[1]

    display_name = (
        "Gold (COMEX futures)"
        if raw_sym in ("GOLD", "GOLD PRICE", "SPOT GOLD", "XAU", "XAUUSD", "XAU-USD")
        else raw_sym
    )
    sym = SYMBOL_ALIASES.get(raw_sym, raw_sym)

    if sym in ("BTC", "BTC-USD", "BTCUSD", "BITCOIN"):
        cg = await _get_json(
            "https://api.coingecko.com/api/v3/simple/price",
            params={"ids": "bitcoin", "vs_currencies": "usd", "include_24hr_change": "true"},
        )
        if isinstance(cg, dict) and isinstance(cg.get("bitcoin"), dict) and cg["bitcoin"].get("usd") is not None:
            price = float(cg["bitcoin"]["usd"])
            chg = cg["bitcoin"].get("usd_24h_change")
            msg = f"Bitcoin is around ${price:,.2f}"
            if chg is not None:
                msg += f" ({float(chg):+.2f}% over 24 hours)"
            out = {"result": msg + "."}
            _ttl_cache_set(_QUOTE_CACHE, raw_sym, (time.monotonic(), out), _QUOTE_CACHE_MAX)
            return out

    if FINNHUB_API_KEY and "-" not in sym and "=" not in sym:
        data = await _get_json(
            "https://finnhub.io/api/v1/quote",
            params={"symbol": sym, "token": FINNHUB_API_KEY},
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
            return {"result": msg + "."}

    yahoo = await _get_json(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{quote_plus(sym)}",
        params={"interval": "1d", "range": "5d"},
        headers=BROWSER_HEADERS,
    )
    if isinstance(yahoo, dict):
        results = yahoo.get("chart", {}).get("result") or []
        if results:
            meta = results[0].get("meta", {})
            price = meta.get("regularMarketPrice")
            day_high = meta.get("regularMarketDayHigh")
            day_low = meta.get("regularMarketDayLow")
            market_time = meta.get("regularMarketTime")
            prev = meta.get("chartPreviousClose") or meta.get("previousClose")

            quote_series = ((results[0].get("indicators") or {}).get("quote") or [{}])[0]
            closes = quote_series.get("close") or []
            highs = quote_series.get("high") or []
            lows = quote_series.get("low") or []
            timestamps = results[0].get("timestamp") or []

            if price is None:
                for idx in range(len(closes) - 1, -1, -1):
                    if closes[idx] is not None:
                        price = closes[idx]
                        if idx < len(timestamps):
                            market_time = timestamps[idx]
                        if day_high is None and idx < len(highs) and highs[idx] is not None:
                            day_high = highs[idx]
                        if day_low is None and idx < len(lows) and lows[idx] is not None:
                            day_low = lows[idx]
                        break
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

            if price is not None:
                msg = f"{display_name} last traded at ${float(price):,.2f}"
                if prev:
                    diff = float(price) - float(prev)
                    pct = (diff / float(prev)) * 100.0 if float(prev) else 0.0
                    msg += f" ({diff:+,.2f}, {pct:+.2f}%)"
                if day_high is not None and day_low is not None:
                    msg += f", day high ${float(day_high):,.2f}, day low ${float(day_low):,.2f}"
                if market_time:
                    msg += f" as of {_format_ts(market_time)}"
                return {"result": msg + "."}

    fb = await search_chain(f"{raw_sym} last closing price high low USD", limit=2)
    if fb:
        return {"result": f"{fb[0]['title']}: {fb[0]['snippet']}"}

    return {"result": f"Couldn't pull a live or last closing quote for {display_name} right now."}


@app.post("/tools/log_call")
async def log_call(
    req: LogCallRequest, x_api_key: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    raw_mins = req.minutes if req.minutes is not None else (req.duration_minutes or 0.0)
    mins = max(0.0, float(raw_mins))
    tracker_usage = _normalize_tracker_usage(tracker_add_minutes(mins))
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
    tracker_usage = _normalize_tracker_usage(tracker_get_usage())
    usage = _load_usage()
    msg = (
        f"For {tracker_usage['month']}, you have used {tracker_usage['used_minutes']} minutes "
        f"with {tracker_usage['remaining_minutes']} minutes remaining "
        f"(limit: {tracker_usage['limit_minutes']} minutes, total calls logged: {usage['total_calls']})."
    )
    return {"usage": {**usage, **tracker_usage}, "result": msg}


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


SMS_FOOTER = " *send reply to 949.620.0762 or assistant.cora@gmail.com"
SMS_MAX_TOTAL_CHARS = 155
SMS_MAX_BODY_CHARS = SMS_MAX_TOTAL_CHARS - len(SMS_FOOTER)  # 98 chars

GSM7_BASIC = set(
    "@£$¥èéùìòÇ\nØø\rÅåΔ_ΦΓΛΩΠΨΣΘΞÆæßÉ !\"#¤%&'()*+,-./0123456789:;<=>?"
    "¡ABCDEFGHIJKLMNOPQRSTUVWXYZÄÖÑÜ§¿abcdefghijklmnopqrstuvwxyzäöñüà"
)
GSM7_EXT = set(r"^{}\[~]|€")


def _check_and_sanitize_sms_body(raw_body: str) -> Tuple[Optional[str], Optional[str]]:
    text = (raw_body or "").strip()
    if not text:
        return None, "Need a message to send."

    for ch in text:
        if ch in ("“", "”", "‘", "’"):
            return None, "Curly quotes are not allowed in texts. Please rephrase with plain quotes and edit your message."
        if ord(ch) > 127 or (ch not in GSM7_BASIC and ch not in GSM7_EXT):
            return None, "Emojis or unsupported characters are not allowed in texts. Please edit your message using plain text only."

    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) > SMS_MAX_BODY_CHARS:
        over_by = len(cleaned) - SMS_MAX_BODY_CHARS
        return (
            None,
            f"That text is {len(cleaned) + len(SMS_FOOTER)} characters with the footer, which is {over_by} over the 155-character limit. Please edit and shorten your message.",
        )
    return cleaned, None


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
