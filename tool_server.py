import json
import os
import threading
import time
import urllib.parse
import urllib.request
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
import uvicorn

app = FastAPI(title="Voice Assistant Tool Server")

TOOL_API_KEY = os.getenv("TOOL_API_KEY", "").strip()
MONTHLY_MINUTES_LIMIT = float(os.getenv("MONTHLY_MINUTES_LIMIT", "1000.0"))
USAGE_FILE = os.getenv("USAGE_FILE", "usage_data.json")
_usage_lock = threading.Lock()


class QuoteRequest(BaseModel):
    symbol: str


class NewsRequest(BaseModel):
    topic: str = "top headlines"


class SearchRequest(BaseModel):
    query: str


class LogCallRequest(BaseModel):
    minutes: float


def _check_api_key(x_api_key: str | None) -> None:
    if TOOL_API_KEY and (x_api_key or "").strip() != TOOL_API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")


def _load_usage() -> dict:
    with _usage_lock:
        if not os.path.exists(USAGE_FILE):
            return {"used_minutes": 0.0, "calls": 0}
        try:
            with open(USAGE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            return {
                "used_minutes": float(data.get("used_minutes", 0.0)),
                "calls": int(data.get("calls", 0)),
            }
        except Exception:
            return {"used_minutes": 0.0, "calls": 0}


def _save_usage(data: dict) -> None:
    with _usage_lock:
        with open(USAGE_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)


def _fetch_json(url: str, timeout: float = 8.0) -> dict | list | None:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; VoiceAssistantToolServer/1.0)"
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


@app.post("/tools/get_quote")
def get_quote(req: QuoteRequest, x_api_key: str | None = Header(default=None)):
    _check_api_key(x_api_key)
    sym = urllib.parse.quote(req.symbol.strip())
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?interval=1d&range=1d"
    data = _fetch_json(url)
    try:
        meta = data["chart"]["result"][0]["meta"]
        price = meta.get("regularMarketPrice")
        prev_close = meta.get("chartPreviousClose") or meta.get("previousClose")
        currency = meta.get("currency", "")
        symbol_out = meta.get("symbol", req.symbol.upper())
        if price is not None:
            if prev_close:
                diff = float(price) - float(prev_close)
                pct = (diff / float(prev_close)) * 100.0
                sign = "+" if diff >= 0 else ""
                return {
                    "result": (
                        f"{symbol_out} is at {price} {currency} "
                        f"({sign}{diff:.2f}, {sign}{pct:.2f}%)."
                    )
                }
            return {"result": f"{symbol_out} is at {price} {currency}."}
    except Exception:
        pass
    return {"result": f"Could not retrieve a quote for {req.symbol} right now."}


@app.post("/tools/get_news")
def get_news(req: NewsRequest, x_api_key: str | None = Header(default=None)):
    _check_api_key(x_api_key)
    query = urllib.parse.quote(f"{req.topic} news")
    url = f"https://api.duckduckgo.com/?q={query}&format=json&no_html=1&skip_disambig=1"
    data = _fetch_json(url)
    headlines = []
    if isinstance(data, dict):
        if data.get("AbstractText"):
            headlines.append(data["AbstractText"])
        for item in data.get("RelatedTopics", [])[:4]:
            if isinstance(item, dict) and item.get("Text"):
                headlines.append(item["Text"])
    if headlines:
        return {"result": " ".join(headlines[:3])}
    return {"result": f"No recent headlines found for {req.topic}."}


@app.post("/tools/web_search")
def web_search(req: SearchRequest, x_api_key: str | None = Header(default=None)):
    _check_api_key(x_api_key)
    query = urllib.parse.quote(req.query.strip())
    url = f"https://api.duckduckgo.com/?q={query}&format=json&no_html=1&skip_disambig=1"
    data = _fetch_json(url)
    snippets = []
    if isinstance(data, dict):
        if data.get("Answer"):
            snippets.append(str(data["Answer"]))
        if data.get("AbstractText"):
            snippets.append(str(data["AbstractText"]))
        for item in data.get("RelatedTopics", [])[:3]:
            if isinstance(item, dict) and item.get("Text"):
                snippets.append(str(item["Text"]))
    if snippets:
        return {"result": " ".join(snippets[:2])}
    return {"result": f"No search summary found for {req.query}."}


@app.post("/tools/get_usage")
def get_usage(x_api_key: str | None = Header(default=None)):
    _check_api_key(x_api_key)
    usage = _load_usage()
    used = round(usage["used_minutes"], 1)
    remaining = round(max(0.0, MONTHLY_MINUTES_LIMIT - usage["used_minutes"]), 1)
    return {
        "result": (
            f"You have used {used} minutes out of {MONTHLY_MINUTES_LIMIT:.0f} "
            f"monthly minutes, with {remaining} minutes remaining."
        )
    }


@app.post("/tools/log_call")
def log_call(req: LogCallRequest, x_api_key: str | None = Header(default=None)):
    _check_api_key(x_api_key)
    added = max(0.0, float(req.minutes))
    usage = _load_usage()
    usage["used_minutes"] = round(usage["used_minutes"] + added, 2)
    usage["calls"] = usage["calls"] + 1
    _save_usage(usage)
    remaining = round(max(0.0, MONTHLY_MINUTES_LIMIT - usage["used_minutes"]), 1)
    return {
        "status": "logged",
        "used_minutes": usage["used_minutes"],
        "remaining_minutes": remaining,
    }


@app.get("/health")
def health():
    return {"status": "ok", "timestamp": int(time.time())}


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8080"))
    uvicorn.run(app, host="0.0.0.0", port=port)
