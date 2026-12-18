import json
import math
import os
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from html import unescape
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote_plus
from zoneinfo import ZoneInfo

import httpx
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Zero-Cost Multi-Tool Voice Server")

DEFAULT_TZ_NAME = os.getenv("DEFAULT_TIMEZONE", "America/Los_Angeles")
DEFAULT_TZ = ZoneInfo(DEFAULT_TZ_NAME)

FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY", "").strip()
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()
EXA_API_KEY = os.getenv("EXA_API_KEY", "").strip()
SERPER_API_KEY = os.getenv("SERPER_API_KEY", "").strip()
TMDB_API_KEY = os.getenv("TMDB_API_KEY", "").strip()
OMDB_API_KEY = os.getenv("OMDB_API_KEY", "").strip()

USER_AGENT = "ZeroCostVoiceAssistant/1.0 (contact@example.com)"
TIMEOUT_SEC = 2.8


class QueryRequest(BaseModel):
    query: str = ""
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


async def _get_json(url: str, params: Optional[Dict[str, Any]] = None, headers: Optional[Dict[str, str]] = None, timeout: float = TIMEOUT_SEC) -> Optional[Any]:
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            resp = await client.get(url, params=params, headers=req_headers)
            if resp.status_code == 200:
                return resp.json()
    except Exception:
        return None
    return None


async def _post_json(url: str, payload: Dict[str, Any], headers: Optional[Dict[str, str]] = None, timeout: float = TIMEOUT_SEC) -> Optional[Any]:
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            resp = await client.post(url, json=payload, headers=req_headers)
            if resp.status_code == 200:
                return resp.json()
    except Exception:
        return None
    return None


async def _get_text(url: str, params: Optional[Dict[str, Any]] = None, headers: Optional[Dict[str, str]] = None, timeout: float = TIMEOUT_SEC) -> Optional[str]:
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            resp = await client.get(url, params=params, headers=req_headers)
            if resp.status_code == 200:
                return resp.text
    except Exception:
        return None
    return None


def _clean_html(text: str) -> str:
    cleaned = re.sub(r"<[^>]+>", " ", text or "")
    cleaned = unescape(cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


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
                items.append({
                    "title": title,
                    "summary": summary,
                    "link": link,
                    "published": pub_date,
                })
            if len(items) >= limit:
                break
    return items


# ==============================================================================
# 0. QUOTE, CALL LOGGING, EMAIL/SMS & USAGE ENDPOINTS (MATCHES hello.py)
# ==============================================================================
@app.post("/tools/get_quote")
async def get_quote(req: QuoteRequest) -> Dict[str, Any]:
    sym = (req.symbol or "").strip().upper()
    if not sym:
        return {"result": "Please specify a ticker or crypto symbol."}

    if FINNHUB_API_KEY and "-" not in sym and "=" not in sym:
        data = await _get_json(
            "https://finnhub.io/api/v1/quote",
            params={"symbol": sym, "token": FINNHUB_API_KEY},
        )
        if isinstance(data, dict) and data.get("c"):
            price = data["c"]
            change = data.get("d")
            pct = data.get("dp")
            msg = f"{sym} is trading at ${price:,.2f}"
            if change is not None and pct is not None:
                msg += f" ({change:+.2f}, {pct:+.2f}%)"
            return {"result": msg + "."}

    yahoo = await _get_json(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{quote_plus(sym)}",
        params={"interval": "1d", "range": "1d"},
    )
    if isinstance(yahoo, dict):
        results = yahoo.get("chart", {}).get("result") or []
        if results:
            meta = results[0].get("meta", {})
            price = meta.get("regularMarketPrice")
            prev = meta.get("chartPreviousClose") or meta.get("previousClose")
            if price is not None:
                msg = f"{sym} is trading at ${float(price):,.2f}"
                if prev:
                    diff = float(price) - float(prev)
                    pct = (diff / float(prev)) * 100.0 if float(prev) else 0.0
                    msg += f" ({diff:+,.2f}, {pct:+.2f}%)"
                return {"result": msg + "."}

    return {"result": f"Could not retrieve a live quote for {sym} right now."}


@app.post("/tools/log_call")
async def log_call(req: LogCallRequest) -> Dict[str, Any]:
    return {"status": "logged", "minutes": round(req.minutes, 2)}


@app.post("/tools/get_usage")
async def get_usage() -> Dict[str, Any]:
    return {"result": "Usage tracking is not connected to persistent storage on this tool server yet."}


@app.post("/tools/read_emails")
async def read_emails(req: EmailReadRequest) -> Dict[str, Any]:
    return {"result": "Gmail is not connected yet."}


@app.post("/tools/send_email")
async def send_email(req: EmailSendRequest) -> Dict[str, Any]:
    return {"result": "Gmail is not connected yet."}


@app.post("/tools/trash_email")
async def trash_email(req: EmailTrashRequest) -> Dict[str, Any]:
    return {"result": "Gmail is not connected yet."}


@app.post("/tools/send_sms")
async def send_sms(req: SmsSendRequest) -> Dict[str, Any]:
    return {"result": "SMS sending is not connected yet."}


@app.post("/tools/read_sms")
async def read_sms(req: SmsReadRequest) -> Dict[str, Any]:
    return {"result": "SMS reading is not connected yet."}


# ==============================================================================
# 1. TIME & TIMEZONE (ZERO-LATENCY zoneinfo + CITY MAPPING)
# ==============================================================================
CITY_TIMEZONES: Dict[str, str] = {
    "los angeles": "America/Los_Angeles",
    "california": "America/Los_Angeles",
    "san francisco": "America/Los_Angeles",
    "san diego": "America/Los_Angeles",
    "fresno": "America/Los_Angeles",
    "seattle": "America/Los_Angeles",
    "portland": "America/Los_Angeles",
    "las vegas": "America/Los_Angeles",
    "phoenix": "America/Phoenix",
    "denver": "America/Denver",
    "salt lake city": "America/Denver",
    "oklahoma city": "America/Chicago",
    "salina": "America/Chicago",
    "chicago": "America/Chicago",
    "dallas": "America/Chicago",
    "houston": "America/Chicago",
    "new york": "America/New_York",
    "nyc": "America/New_York",
    "washington": "America/New_York",
    "washington dc": "America/New_York",
    "boston": "America/New_York",
    "miami": "America/New_York",
    "atlanta": "America/New_York",
    "lykens": "America/New_York",
    "honolulu": "Pacific/Honolulu",
    "anchorage": "America/Anchorage",
    "london": "Europe/London",
    "paris": "Europe/Paris",
    "berlin": "Europe/Berlin",
    "tokyo": "Asia/Tokyo",
    "seoul": "Asia/Seoul",
    "sydney": "Australia/Sydney",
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
async def get_time(req: QueryRequest) -> Dict[str, Any]:
    target = req.tz_name or req.location or req.query
    tz_id, tz = resolve_timezone(target)
    now = datetime.now(tz)
    return {
        "timezone": tz_id,
        "date": now.strftime("%A, %B %d, %Y"),
        "time": now.strftime("%I:%M:%S %p"),
        "iso": now.isoformat(),
        "summary": f"It is {now.strftime('%I:%M %p')} on {now.strftime('%A, %B %d, %Y')} ({tz_id}).",
    }


# ==============================================================================
# 2. UNIT CONVERSIONS (100% LOCAL PYTHON)
# ==============================================================================
LENGTH_TO_METERS = {
    "m": 1.0, "meter": 1.0, "meters": 1.0,
    "km": 1000.0, "kilometer": 1000.0, "kilometers": 1000.0,
    "cm": 0.01, "centimeter": 0.01, "centimeters": 0.01,
    "mm": 0.001, "millimeter": 0.001, "millimeters": 0.001,
    "mi": 1609.344, "mile": 1609.344, "miles": 1609.344,
    "ft": 0.3048, "foot": 0.3048, "feet": 0.3048,
    "in": 0.0254, "inch": 0.0254, "inches": 0.0254,
    "yd": 0.9144, "yard": 0.9144, "yards": 0.9144,
}

MASS_TO_KG = {
    "kg": 1.0, "kilogram": 1.0, "kilograms": 1.0,
    "g": 0.001, "gram": 0.001, "grams": 0.001,
    "mg": 1e-6, "milligram": 1e-6, "milligrams": 1e-6,
    "lb": 0.45359237, "lbs": 0.45359237, "pound": 0.45359237, "pounds": 0.45359237,
    "oz": 0.028349523125, "ounce": 0.028349523125, "ounces": 0.028349523125,
}

VOLUME_TO_LITERS = {
    "l": 1.0, "liter": 1.0, "liters": 1.0,
    "ml": 0.001, "milliliter": 0.001, "milliliters": 0.001,
    "gal": 3.785411784, "gallon": 3.785411784, "gallons": 3.785411784,
    "qt": 0.946352946, "quart": 0.946352946, "quarts": 0.946352946,
    "pt": 0.473176473, "pint": 0.473176473, "pints": 0.473176473,
    "cup": 0.2365882365, "cups": 0.2365882365,
    "tbsp": 0.01478676478125, "tablespoon": 0.01478676478125, "tablespoons": 0.01478676478125,
    "tsp": 0.00492892159375, "teaspoon": 0.00492892159375, "teaspoons": 0.00492892159375,
    "floz": 0.0295735295625, "fl_oz": 0.0295735295625, "fluid_ounce": 0.0295735295625, "fluid_ounces": 0.0295735295625,
}

SPEED_TO_MPS = {
    "mps": 1.0, "m/s": 1.0,
    "kph": 1.0 / 3.6, "km/h": 1.0 / 3.6, "kmh": 1.0 / 3.6,
    "mph": 0.44704, "mi/h": 0.44704,
    "knot": 0.514444, "knots": 0.514444,
}


def _convert_units(val: float, u_from: str, u_to: str) -> Optional[float]:
    f = u_from.strip().lower().replace(" ", "_")
    t = u_to.strip().lower().replace(" ", "_")

    temp_aliases = {
        "c": "C", "celsius": "C",
        "f": "F", "fahrenheit": "F",
        "k": "K", "kelvin": "K",
    }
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
async def convert_units(req: QueryRequest) -> Dict[str, Any]:
    val = req.value
    u_from = req.from_unit
    u_to = req.to_unit

    if val is None or not u_from or not u_to:
        m = re.search(r"(-?\d+(?:\.\d+)?)\s*([a-zA-Z/°]+)\s+(?:to|in)\s+([a-zA-Z/°]+)", req.query or "")
        if m:
            val = float(m.group(1))
            u_from = m.group(2)
            u_to = m.group(3)

    if val is None or not u_from or not u_to:
        return {"error": "Could not parse conversion value or units.", "summary": "Please specify the number and source/target units."}

    converted = _convert_units(val, u_from, u_to)
    if converted is None:
        return {"error": f"Unsupported unit pair: {u_from} -> {u_to}", "summary": f"I cannot convert {u_from} to {u_to} directly."}

    rounded = round(converted, 4)
    return {
        "value": val,
        "from_unit": u_from,
        "to_unit": u_to,
        "result": rounded,
        "summary": f"{val} {u_from} equals {rounded} {u_to}.",
    }


# ==============================================================================
# 3. WEB SEARCH FALLBACK CHAIN (TAVILY -> EXA -> SERPER -> DUCKDUCKGO -> WIKI)
# ==============================================================================
async def search_chain(query: str, limit: int = 5) -> List[Dict[str, str]]:
    if TAVILY_API_KEY:
        data = await _post_json(
            "https://api.tavily.com/search",
            {"api_key": TAVILY_API_KEY, "query": query, "max_results": limit, "search_depth": "basic"},
        )
        if data and isinstance(data.get("results"), list) and data["results"]:
            return [
                {
                    "title": r.get("title", ""),
                    "snippet": _clean_html(r.get("content", ""))[:280],
                    "url": r.get("url", ""),
                    "source": "tavily",
                }
                for r in data["results"][:limit]
            ]

    if EXA_API_KEY:
        data = await _post_json(
            "https://api.exa.ai/search",
            {"query": query, "numResults": limit, "contents": {"text": {"maxCharacters": 280}}},
            headers={"x-api-key": EXA_API_KEY},
        )
        if data and isinstance(data.get("results"), list) and data["results"]:
            return [
                {
                    "title": r.get("title", ""),
                    "snippet": _clean_html(r.get("text", ""))[:280],
                    "url": r.get("url", ""),
                    "source": "exa",
                }
                for r in data["results"][:limit]
            ]

    if SERPER_API_KEY:
        data = await _post_json(
            "https://google.serper.dev/search",
            {"q": query, "num": limit},
            headers={"X-API-KEY": SERPER_API_KEY},
        )
        if data and isinstance(data.get("organic"), list) and data["organic"]:
            return [
                {
                    "title": r.get("title", ""),
                    "snippet": _clean_html(r.get("snippet", ""))[:280],
                    "url": r.get("link", ""),
                    "source": "serper",
                }
                for r in data["organic"][:limit]
            ]

    ddg = await _get_json("https://api.duckduckgo.com/", params={"q": query, "format": "json", "no_html": "1"})
    if ddg:
        out: List[Dict[str, str]] = []
        if ddg.get("AbstractText"):
            out.append({
                "title": ddg.get("Heading") or query,
                "snippet": _clean_html(ddg["AbstractText"])[:280],
                "url": ddg.get("AbstractURL", ""),
                "source": "duckduckgo",
            })
        for topic in ddg.get("RelatedTopics", [])[:limit]:
            if isinstance(topic, dict) and topic.get("Text"):
                out.append({
                    "title": topic.get("Text", "")[:80],
                    "snippet": _clean_html(topic.get("Text", ""))[:280],
                    "url": topic.get("FirstURL", ""),
                    "source": "duckduckgo",
                })
        if out:
            return out[:limit]

    wiki = await _get_json(
        "https://en.wikipedia.org/w/api.php",
        params={"action": "opensearch", "search": query, "limit": limit, "namespace": "0", "format": "json"},
    )
    if wiki and isinstance(wiki, list) and len(wiki) >= 4 and wiki[1]:
        return [
            {
                "title": wiki[1][i],
                "snippet": wiki[2][i] if i < len(wiki[2]) else wiki[1][i],
                "url": wiki[3][i] if i < len(wiki[3]) else "",
                "source": "wikipedia",
            }
            for i in range(min(limit, len(wiki[1])))
        ]

    return []


@app.post("/tools/web_search")
async def web_search(req: QueryRequest) -> Dict[str, Any]:
    results = await search_chain(req.query)
    if not results:
        return {"results": [], "summary": f"No search results found for '{req.query}'."}
    lines = [f"- {r['title']}: {r['snippet']}" for r in results[:3]]
    return {
        "results": results,
        "source": results[0]["source"],
        "summary": "\n".join(lines),
    }


# ==============================================================================
# 4. NEWS CHAIN (CONSERVATIVE/MAGA DEFAULT, POLITICS, MARKETS, LOCAL, SPACE, WIRES)
# ==============================================================================
CONSERVATIVE_MAGA_FEEDS = [
    ("Fox News Politics", "https://moxie.foxnews.com/google-publisher/politics.xml"),
    ("The Daily Wire", "https://www.dailywire.com/feeds/rss.xml"),
    ("The Gateway Pundit", "https://www.thegatewaypundit.com/feed"),
    ("RedState", "https://redstate.com/feed"),
    ("Washington Examiner", "https://www.washingtonexaminer.com/feed/"),
    ("The Daily Signal", "https://www.dailysignal.com/feed/"),
    ("National Review", "https://www.nationalreview.com/feed/"),
    ("New York Post", "https://nypost.com/feed/"),
    ("Hot Air", "https://hotair.com/feed"),
]

MAINSTREAM_POLITICS_FEEDS = [
    ("NPR Politics", "https://feeds.npr.org/1014/rss.xml"),
    ("Politico", "https://www.politico.com/rss/politicopicks.xml"),
    ("The Hill", "https://thehill.com/news/feed"),
    ("RealClearPolitics", "https://www.realclearpolitics.com/index.xml"),
]

MARKET_NEWS_FEEDS = [
    ("MarketWatch Top Stories", "https://feeds.marketwatch.com/marketwatch/topstories"),
    ("MarketWatch Bulletins", "https://feeds.marketwatch.com/marketwatch/bulletins"),
    ("Seeking Alpha", "https://seekingalpha.com/market_currents.xml"),
    ("CNBC", "https://www.cnbc.com/id/100003114/device/rss/rss.html"),
]

SPACE_NEWS_FEEDS = [
    ("Spaceflight Now", "https://spaceflightnow.com/feed/"),
    ("Space.com", "https://www.space.com/feeds/all"),
]


async def _fetch_feed_chain(feeds: List[Tuple[str, str]], limit: int = 5) -> Tuple[str, List[Dict[str, str]]]:
    for name, url in feeds:
        xml_text = await _get_text(url)
        if xml_text:
            parsed = _parse_rss_items(xml_text, limit=limit)
            if parsed:
                return name, parsed
    return "", []


@app.post("/tools/get_news")
async def get_news(req: QueryRequest) -> Dict[str, Any]:
    q = (req.query or "").strip()
    cat = (req.category or "").strip().lower()
    lean = (req.lean or "conservative").strip().lower()
    loc = (req.location or "").strip()

    if not cat:
        ql = q.lower()
        if any(k in ql for k in ("spacex", "starship", "nasa", "rocket", "launch", "orbit", "space")):
            cat = "space"
        elif any(k in ql for k in ("stock", "market", "wall street", "nasdaq", "dow", "s&p", "earnings", "fed", "inflation")):
            cat = "markets"
        elif loc or any(k in ql for k in ("salina", "lykens", "local news", "city council", "mayor")):
            cat = "local"
        elif any(k in ql for k in ("trump", "biden", "congress", "senate", "house", "election", "democrat", "republican", "gop", "maga", "white house", "politics")):
            cat = "politics"
        else:
            cat = "general"

    if cat == "markets" and FINNHUB_API_KEY:
        fin_news = await _get_json(
            "https://finnhub.io/api/v1/news",
            params={"category": "general", "token": FINNHUB_API_KEY},
        )
        if isinstance(fin_news, list) and fin_news:
            items = [
                {
                    "title": n.get("headline", ""),
                    "summary": _clean_html(n.get("summary", ""))[:220],
                    "published": _format_ts(n.get("datetime")),
                    "link": n.get("url", ""),
                }
                for n in fin_news[:5]
                if n.get("headline")
            ]
            if items:
                return {"category": "markets", "source": "Finnhub", "items": items, "summary": "\n".join(f"- {i['title']}" for i in items)}

    if cat == "markets":
        src_name, items = await _fetch_feed_chain(MARKET_NEWS_FEEDS)
        if items:
            return {"category": "markets", "source": src_name, "items": items, "summary": "\n".join(f"- {i['title']}" for i in items)}

    if cat == "space":
        src_name, items = await _fetch_feed_chain(SPACE_NEWS_FEEDS)
        if items:
            return {"category": "space", "source": src_name, "items": items, "summary": "\n".join(f"- {i['title']}" for i in items)}

    if cat == "local":
        local_q = loc or q or "local news"
        gn_url = f"https://news.google.com/rss/search?q={quote_plus(local_q)}&hl=en-US&gl=US&ceid=US:en"
        xml_text = await _get_text(gn_url)
        items = _parse_rss_items(xml_text or "", limit=5)
        if items:
            return {"category": "local", "location": local_q, "source": "Google News RSS", "items": items, "summary": "\n".join(f"- {i['title']}" for i in items)}

    if cat == "politics":
        if lean in ("liberal", "mainstream", "left", "center"):
            primary_feeds = MAINSTREAM_POLITICS_FEEDS + CONSERVATIVE_MAGA_FEEDS[:2]
        else:
            primary_feeds = CONSERVATIVE_MAGA_FEEDS + MAINSTREAM_POLITICS_FEEDS[:2]

        if q:
            search_q = f"{q} ({'conservative OR MAGA' if lean in ('conservative', 'maga', 'right') else 'politics'})"
            gn_url = f"https://news.google.com/rss/search?q={quote_plus(search_q)}&hl=en-US&gl=US&ceid=US:en"
            xml_text = await _get_text(gn_url)
            q_items = _parse_rss_items(xml_text or "", limit=5)
            if q_items:
                return {"category": "politics", "lean": lean, "source": "Google News RSS", "items": q_items, "summary": "\n".join(f"- {i['title']}" for i in q_items)}

        src_name, items = await _fetch_feed_chain(primary_feeds)
        if items:
            return {"category": "politics", "lean": lean, "source": src_name, "items": items, "summary": "\n".join(f"- {i['title']}" for i in items)}

    wire_queries = []
    if q:
        wire_queries.append(f"{q} site:reuters.com")
        wire_queries.append(f"{q} site:apnews.com")
        wire_queries.append(q)
    else:
        wire_queries.append("site:reuters.com top news")
        wire_queries.append("site:apnews.com top news")
        wire_queries.append("top headlines today")

    for wq in wire_queries:
        gn_url = f"https://news.google.com/rss/search?q={quote_plus(wq)}&hl=en-US&gl=US&ceid=US:en"
        xml_text = await _get_text(gn_url)
        items = _parse_rss_items(xml_text or "", limit=5)
        if items:
            return {"category": cat, "source": "Google News RSS", "items": items, "summary": "\n".join(f"- {i['title']}" for i in items)}

    fb = await search_chain(f"{q or 'latest news'} news headlines", limit=4)
    if fb:
        return {"category": cat, "source": fb[0]["source"], "items": fb, "summary": "\n".join(f"- {r['title']}: {r['snippet']}" for r in fb)}

    return {"category": cat, "items": [], "summary": "Could not retrieve fresh news headlines at the moment."}


# ==============================================================================
# 5. CURRENCY EXCHANGE RATES (FRANKFURTER + FALLBACK)
# ==============================================================================
CURRENCY_WORDS = {
    "dollar": "USD", "usd": "USD", "us dollar": "USD",
    "euro": "EUR", "euros": "EUR", "eur": "EUR",
    "yen": "JPY", "japanese yen": "JPY", "jpy": "JPY",
    "pound": "GBP", "british pound": "GBP", "gbp": "GBP",
    "cad": "CAD", "canadian dollar": "CAD",
    "aud": "AUD", "australian dollar": "AUD",
    "chf": "CHF", "franc": "CHF",
    "cny": "CNY", "yuan": "CNY",
    "mxn": "MXN", "peso": "MXN",
}


def _detect_pair(query: str, base: Optional[str], quote: Optional[str]) -> Tuple[str, str]:
    if base and quote:
        return base.strip().upper(), quote.strip().upper()
    ql = (query or "").lower()
    found: List[str] = []
    for word, code in CURRENCY_WORDS.items():
        if re.search(rf"\b{re.escape(word)}\b", ql) and code not in found:
            found.append(code)
    if len(found) >= 2:
        return found[0], found[1]
    if len(found) == 1:
        return found[0], "EUR" if found[0] == "USD" else "USD"
    return "USD", "EUR"


@app.post("/tools/get_fx")
async def get_fx(req: QueryRequest) -> Dict[str, Any]:
    base_code, quote_code = _detect_pair(req.query, req.base, req.quote)
    if base_code == quote_code:
        return {"base": base_code, "quote": quote_code, "rate": 1.0, "summary": f"1 {base_code} equals 1.0 {quote_code}."}

    v2 = await _get_json(f"https://api.frankfurter.dev/v2/rate/{base_code.lower()}/{quote_code.lower()}")
    if isinstance(v2, dict) and v2.get("rate") is not None:
        rate = float(v2["rate"])
        dt = v2.get("date", _now_local().strftime("%Y-%m-%d"))
        return {
            "base": base_code,
            "quote": quote_code,
            "rate": rate,
            "date": dt,
            "source": "Frankfurter v2",
            "summary": f"1 {base_code} is {rate} {quote_code} (as of {dt}).",
        }

    v1 = await _get_json("https://api.frankfurter.dev/v1/latest", params={"base": base_code, "symbols": quote_code})
    if isinstance(v1, dict) and isinstance(v1.get("rates"), dict) and quote_code in v1["rates"]:
        rate = float(v1["rates"][quote_code])
        dt = v1.get("date", _now_local().strftime("%Y-%m-%d"))
        return {
            "base": base_code,
            "quote": quote_code,
            "rate": rate,
            "date": dt,
            "source": "Frankfurter v1",
            "summary": f"1 {base_code} is {rate} {quote_code} (as of {dt}).",
        }

    er = await _get_json(f"https://open.er-api.com/v6/latest/{base_code}")
    if isinstance(er, dict) and isinstance(er.get("rates"), dict) and quote_code in er["rates"]:
        rate = float(er["rates"][quote_code])
        return {
            "base": base_code,
            "quote": quote_code,
            "rate": rate,
            "source": "OpenER-API",
            "summary": f"1 {base_code} is {rate} {quote_code}.",
        }

    return {"base": base_code, "quote": quote_code, "summary": f"Could not retrieve exchange rate for {base_code}/{quote_code}."}


# ==============================================================================
# 6. HOLIDAY CALENDAR DATES (NAGER.DATE v4)
# ==============================================================================
@app.post("/tools/get_holidays")
async def get_holidays(req: QueryRequest) -> Dict[str, Any]:
    country = (req.country_code or "US").strip().upper()
    year = req.year or _now_local().year
    data = await _get_json(f"https://nagerholidays.com/api/v4/Holidays/{country}/{year}")
    if isinstance(data, list) and data:
        holidays = [
            {
                "date": h.get("date"),
                "name": h.get("name"),
                "types": h.get("holidayTypes", []),
            }
            for h in data
        ]
        summary_lines = [f"- {h['date']}: {h['name']}" for h in holidays[:12]]
        return {
            "country": country,
            "year": year,
            "source": "Nager.Date v4",
            "holidays": holidays,
            "summary": f"{country} holidays in {year}:\n" + "\n".join(summary_lines),
        }
    return {"country": country, "year": year, "holidays": [], "summary": f"No holiday data found for {country} in {year}."}


# ==============================================================================
# 7. EARTHQUAKES (USGS FDSN GEOJSON + WEB SEARCH FALLBACK)
# ==============================================================================
@app.post("/tools/get_earthquakes")
async def get_earthquakes(req: QueryRequest) -> Dict[str, Any]:
    days = req.days if req.days and req.days > 0 else 7
    min_mag = req.min_magnitude if req.min_magnitude is not None else 2.5
    now_utc = datetime.now(timezone.utc)
    start_iso = (now_utc - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%S")

    params: Dict[str, Any] = {
        "format": "geojson",
        "starttime": start_iso,
        "minmagnitude": min_mag,
        "orderby": "time",
        "limit": 10,
    }
    loc_text = (req.location or req.query or "").strip().lower()
    if "california" in loc_text or "ca" in loc_text.split():
        params.update({"minlatitude": 32.5, "maxlatitude": 42.0, "minlongitude": -124.5, "maxlongitude": -114.0})

    geo = await _get_json("https://earthquake.usgs.gov/fdsnws/event/1/query", params=params)
    if isinstance(geo, dict) and isinstance(geo.get("features"), list) and geo["features"]:
        quakes = []
        for feat in geo["features"][:6]:
            props = feat.get("properties", {})
            geom = feat.get("geometry", {}).get("coordinates", [None, None, None])
            mag = props.get("mag")
            place = props.get("place", "Unknown location")
            when_str = _format_ts(props.get("time"), req.tz_name)
            depth_km = geom[2] if len(geom) >= 3 else None
            quakes.append({
                "magnitude": mag,
                "place": place,
                "time": when_str,
                "depth_km": depth_km,
            })
        summary_lines = [f"- M{q['magnitude']} — {q['place']} ({q['time']})" for q in quakes]
        return {
            "source": "USGS",
            "earthquakes": quakes,
            "summary": "Recent earthquakes:\n" + "\n".join(summary_lines),
        }

    fb = await search_chain(f"recent earthquakes {req.location or req.query or 'worldwide'}", limit=4)
    if fb:
        return {"source": fb[0]["source"], "results": fb, "summary": "\n".join(f"- {r['title']}: {r['snippet']}" for r in fb)}

    return {"earthquakes": [], "summary": "No recent earthquake events matched your criteria."}


# ==============================================================================
# 8. BUSINESS / AGENCY / COMPANY LOOKUP (ADDRESS, PHONE, PUBLIC EMAIL)
# ==============================================================================
EMAIL_REGEX = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")


@app.post("/tools/lookup_business")
async def lookup_business(req: QueryRequest) -> Dict[str, Any]:
    target = (req.query or "").strip()
    if not target:
        return {"summary": "Please specify the company, business, or agency name."}

    osm = await _get_json(
        "https://nominatim.openstreetmap.org/search",
        params={"q": target, "format": "jsonv2", "addressdetails": 1, "extratags": 1, "limit": 3},
    )

    address = ""
    phone = ""
    email = ""
    website = ""
    lat = None
    lon = None

    if isinstance(osm, list) and osm:
        top = osm[0]
        address = top.get("display_name", "")
        lat = top.get("lat")
        lon = top.get("lon")
        extratags = top.get("extratags") or {}
        phone = extratags.get("phone") or extratags.get("contact:phone") or ""
        email = extratags.get("email") or extratags.get("contact:email") or ""
        website = extratags.get("website") or extratags.get("contact:website") or ""

    search_results = await search_chain(f"{target} address phone number email contact", limit=5)
    found_emails: List[str] = []
    if email:
        found_emails.append(email)

    for r in search_results:
        blob = f"{r.get('title', '')} {r.get('snippet', '')}"
        for match in EMAIL_REGEX.findall(blob):
            low_m = match.lower()
            if not low_m.endswith((".png", ".jpg", ".jpeg", ".gif", ".webp")) and match not in found_emails:
                found_emails.append(match)
        if not phone:
            pm = re.search(r"(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}", blob)
            if pm:
                phone = pm.group(0)

    if not found_emails and search_results:
        for r in search_results[:2]:
            url = r.get("url", "")
            if url and any(k in url.lower() for k in ("contact", ".gov", "support", "about")):
                html_txt = await _get_text(url, timeout=2.0)
                if html_txt:
                    for match in EMAIL_REGEX.findall(html_txt):
                        if match not in found_emails and not match.endswith((".png", ".js", ".css")):
                            found_emails.append(match)
                            break
                if found_emails:
                    break

    parts = [f"Name/Query: {target}"]
    if address:
        parts.append(f"Address: {address}")
    if phone:
        parts.append(f"Phone: {phone}")
    if found_emails:
        parts.append(f"Email: {', '.join(found_emails[:3])}")
    else:
        parts.append("Email: No public email address directly listed (may use an online contact form or phone line).")
    if website:
        parts.append(f"Website: {website}")

    return {
        "query": target,
        "address": address,
        "phone": phone,
        "emails": found_emails[:3],
        "lat": lat,
        "lon": lon,
        "search_results": search_results[:3],
        "summary": "\n".join(parts),
    }


# ==============================================================================
# 9. MUSIC & MOVIES (MUSICBRAINZ / ITUNES / TMDB / OMDB + SEARCH CHAIN)
# ==============================================================================
@app.post("/tools/lookup_media")
async def lookup_media(req: QueryRequest) -> Dict[str, Any]:
    q = (req.query or "").strip()
    ql = q.lower()
    if not q:
        return {"summary": "Please specify a band, album, song, movie, or actor."}

    is_music = any(k in ql for k in ("album", "song", "songs", "tracklist", "band", "singer", "artist", "discography"))
    is_movie = any(k in ql for k in ("movie", "film", "actress", "actor", "cast", "character", "director", "scene"))

    if is_music and not is_movie:
        mb = await _get_json("https://musicbrainz.org/ws/2/release-group", params={"query": q, "fmt": "json", "limit": 5})
        if isinstance(mb, dict) and isinstance(mb.get("release-groups"), list) and mb["release-groups"]:
            rgs = mb["release-groups"]
            lines = []
            for rg in rgs[:5]:
                title = rg.get("title", "")
                date = rg.get("first-release-date", "")
                artists = ", ".join(ac.get("name", "") for ac in rg.get("artist-credit", []) if isinstance(ac, dict) and ac.get("name"))
                lines.append(f"- {title} ({date or 'n/a'}) by {artists or q}")
            return {"source": "MusicBrainz", "results": rgs[:5], "summary": "\n".join(lines)}

        itunes = await _get_json("https://itunes.apple.com/search", params={"term": q, "limit": 5})
        if isinstance(itunes, dict) and isinstance(itunes.get("results"), list) and itunes["results"]:
            lines = []
            for it in itunes["results"][:5]:
                lines.append(f"- {it.get('collectionName') or it.get('trackName')} — {it.get('artistName')} ({it.get('releaseDate', '')[:4]})")
            return {"source": "iTunes", "results": itunes["results"][:5], "summary": "\n".join(lines)}

    if is_movie and TMDB_API_KEY:
        cleaned_q = re.sub(r"\b(movie|film|who is the actress in|who played|character)\b", "", q, flags=re.I).strip() or q
        tmdb = await _get_json(
            "https://api.themoviedb.org/3/search/movie",
            params={"api_key": TMDB_API_KEY, "query": cleaned_q},
        )
        if isinstance(tmdb, dict) and isinstance(tmdb.get("results"), list) and tmdb["results"]:
            m0 = tmdb["results"][0]
            mid = m0.get("id")
            credits = await _get_json(f"https://api.themoviedb.org/3/movie/{mid}/credits", params={"api_key": TMDB_API_KEY}) if mid else None
            cast_names = []
            if isinstance(credits, dict) and isinstance(credits.get("cast"), list):
                cast_names = [f"{c.get('name')} as {c.get('character')}" for c in credits["cast"][:6]]
            summary = f"{m0.get('title')} ({m0.get('release_date', '')[:4]}): {m0.get('overview', '')}"
            if cast_names:
                summary += "\nCast: " + "; ".join(cast_names)
            return {"source": "TMDB", "movie": m0, "cast": cast_names, "summary": summary}

    fb = await search_chain(q, limit=5)
    if fb:
        return {"source": fb[0]["source"], "results": fb, "summary": "\n".join(f"- {r['title']}: {r['snippet']}" for r in fb)}

    return {"summary": f"Could not find media information for '{q}'."}


# ==============================================================================
# 10. DISTANCE & TRAVEL TIME (HAVERSINE + OSRM + SEARCH FALLBACK)
# ==============================================================================
def _haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r_miles = 3958.7613
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r_miles * math.asin(math.sqrt(a))


async def _geocode_city(place: str) -> Optional[Tuple[float, float, str]]:
    res = await _get_json("https://nominatim.openstreetmap.org/search", params={"q": place, "format": "jsonv2", "limit": 1})
    if isinstance(res, list) and res:
        top = res[0]
        try:
            return float(top["lat"]), float(top["lon"]), top.get("display_name", place)
        except Exception:
            return None
    return None


@app.post("/tools/get_distance")
async def get_distance(req: QueryRequest) -> Dict[str, Any]:
    origin = (req.origin or "").strip()
    dest = (req.destination or "").strip()

    if not origin or not dest:
        m = re.search(r"(?:from|between)\s+(.+?)\s+(?:to|and)\s+(.+?)(?:\?|$|by\b)", req.query or "", flags=re.I)
        if m:
            origin = m.group(1).strip()
            dest = m.group(2).strip()

    if not origin or not dest:
        return {"summary": "Please provide both an origin and a destination."}

    g1 = await _geocode_city(origin)
    g2 = await _geocode_city(dest)

    straight_miles: Optional[float] = None
    straight_km: Optional[float] = None
    if g1 and g2:
        straight_miles = round(_haversine_miles(g1[0], g1[1], g2[0], g2[1]), 1)
        straight_km = round(straight_miles * 1.609344, 1)

        osrm_url = f"https://router.project-osrm.org/route/v1/driving/{g1[1]},{g1[0]};{g2[1]},{g2[0]}"
        route = await _get_json(osrm_url, params={"overview": "false"})
        if isinstance(route, dict) and isinstance(route.get("routes"), list) and route["routes"]:
            r0 = route["routes"][0]
            drive_miles = round(float(r0.get("distance", 0.0)) / 1609.344, 1)
            drive_sec = float(r0.get("duration", 0.0))
            hours = int(drive_sec // 3600)
            mins = int((drive_sec % 3600) // 60)
            dur_str = f"{hours} hr {mins} min" if hours else f"{mins} min"
            return {
                "origin": origin,
                "destination": dest,
                "driving_miles": drive_miles,
                "driving_duration": dur_str,
                "straight_line_miles": straight_miles,
                "straight_line_km": straight_km,
                "source": "OSRM + Haversine",
                "summary": f"Driving from {origin} to {dest} is about {drive_miles} miles ({dur_str}). Straight-line distance is {straight_miles} miles ({straight_km} km).",
            }

        return {
            "origin": origin,
            "destination": dest,
            "straight_line_miles": straight_miles,
            "straight_line_km": straight_km,
            "source": "Haversine",
            "summary": f"Straight-line distance from {origin} to {dest} is about {straight_miles} miles ({straight_km} km).",
        }

    fb = await search_chain(f"distance and driving time from {origin} to {dest}", limit=3)
    if fb:
        return {"source": fb[0]["source"], "results": fb, "summary": "\n".join(f"- {r['title']}: {r['snippet']}" for r in fb)}

    return {"summary": f"Could not compute distance between {origin} and {dest}."}


# ==============================================================================
# 11. MEDICATIONS (OPENFDA DRUG LABEL + DAILYMED + SEARCH FALLBACK)
# ==============================================================================
@app.post("/tools/lookup_medication")
async def lookup_medication(req: QueryRequest) -> Dict[str, Any]:
    drug = (req.query or "").strip()
    if not drug:
        return {"summary": "Please name the medication you would like information about."}

    cleaned = re.sub(r"\b(medication|drug|medicine|pill|side effects|dosage|uses|for|what is)\b", "", drug, flags=re.I).strip() or drug

    fda = await _get_json(
        "https://api.fda.gov/drug/label.json",
        params={"search": f'openfda.brand_name:"{cleaned}" OR openfda.generic_name:"{cleaned}"', "limit": 1},
    )
    if isinstance(fda, dict) and isinstance(fda.get("results"), list) and fda["results"]:
        item = fda["results"][0]
        openfda = item.get("openfda", {})
        brand = ", ".join(openfda.get("brand_name", [])[:2]) or cleaned
        generic = ", ".join(openfda.get("generic_name", [])[:2])
        indications = _clean_html(" ".join(item.get("indications_and_usage", [])))[:320]
        warnings = _clean_html(" ".join(item.get("warnings_and_precautions", item.get("warnings", []))))[:280]
        adverse = _clean_html(" ".join(item.get("adverse_reactions", [])))[:240]

        parts = [f"Medication: {brand}" + (f" (Generic: {generic})" if generic else "")]
        if indications:
            parts.append(f"Uses: {indications}")
        if warnings:
            parts.append(f"Warnings: {warnings}")
        if adverse:
            parts.append(f"Adverse reactions: {adverse}")
        parts.append("Note: Informational summary from official labeling; consult a doctor or pharmacist for medical advice.")

        return {
            "source": "openFDA",
            "brand": brand,
            "generic": generic,
            "summary": "\n".join(parts),
        }

    dm = await _get_json(
        "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json",
        params={"drug_name": cleaned, "page_size": 3},
    )
    if isinstance(dm, dict) and isinstance(dm.get("data"), list) and dm["data"]:
        titles = [d.get("title", "") for d in dm["data"] if d.get("title")]
        if titles:
            return {
                "source": "NIH DailyMed",
                "titles": titles,
                "summary": "DailyMed labeling matches:\n" + "\n".join(f"- {t}" for t in titles) + "\nNote: Consult a healthcare professional for personal guidance.",
            }

    fb = await search_chain(f"{cleaned} medication prescribing label uses side effects", limit=3)
    if fb:
        return {"source": fb[0]["source"], "results": fb, "summary": "\n".join(f"- {r['title']}: {r['snippet']}" for r in fb)}

    return {"summary": f"No medication label information found for '{cleaned}'."}


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok", "default_timezone": DEFAULT_TZ_NAME}


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
