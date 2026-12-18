import argparse
import asyncio
import json
import logging
import os
import signal
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger("kore.hello")
logging.basicConfig(level=logging.INFO)


@dataclass
class KoreConfig:
    voice_name: str = "Kore"
    model_name: str = "gemini-2.5-flash"
    dtmf_pause_sec: int = 20
    dtmf_digit: str = "1"
    post_dtmf_greeting_delay_sec: int = 7
    nominatim_user_agent: str = "KoreVoiceAssistant/1.0"
    finnhub_key: str = os.getenv("FINNHUB_API_KEY", "")
    tavily_key: str = os.getenv("TAVILY_API_KEY", "")
    exa_key: str = os.getenv("EXA_API_KEY", "")
    serper_key: str = os.getenv("SERPER_API_KEY", "")
    firecrawl_key: str = os.getenv("FIRECRAWL_API_KEY", "")
    serpapi_key: str = os.getenv("SERPAPI_API_KEY", "")
    openweather_key: str = os.getenv("OPENWEATHER_API_KEY", "")
    api_sports_key: str = os.getenv("API_SPORTS_KEY", "")
    omdb_key: str = os.getenv("OMDB_API_KEY", "")
    livekit_url: str = os.getenv("LIVEKIT_URL", "")
    google_api_key: str = os.getenv("GOOGLE_API_KEY", "")
    tool_server_url: str = os.getenv("TOOL_SERVER_URL", "")
    marketcheck_key: Optional[str] = None
    tmdb_key: Optional[str] = None


CONFIG = KoreConfig()


def _http_get_json(url: str, headers: Optional[dict[str, str]] = None, timeout: int = 12) -> dict[str, Any]:
    req_headers = {"User-Agent": CONFIG.nominatim_user_agent, "Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(
    url: str, payload: dict[str, Any], headers: Optional[dict[str, str]] = None, timeout: int = 15
) -> dict[str, Any]:
    req_headers = {
        "User-Agent": CONFIG.nominatim_user_agent,
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if headers:
        req_headers.update(headers)
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def search_chain(query: str, max_results: int = 5) -> dict[str, Any]:
    """Multi-provider search chain with Tavily, Exa, Serper, and SerpApi."""
    errors: list[str] = []

    if CONFIG.tavily_key:
        try:
            res = _http_post_json(
                "https://api.tavily.com/search",
                {"api_key": CONFIG.tavily_key, "query": query, "max_results": max_results},
            )
            results = [
                {
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "snippet": item.get("content", ""),
                }
                for item in res.get("results", [])[:max_results]
            ]
            if results:
                return {"provider": "tavily", "results": results}
        except Exception as exc:
            errors.append(f"tavily: {exc}")

    if CONFIG.exa_key:
        try:
            res = _http_post_json(
                "https://api.exa.ai/search",
                {"query": query, "numResults": max_results, "contents": {"text": {"maxCharacters": 500}}},
                headers={"x-api-key": CONFIG.exa_key},
            )
            results = [
                {
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "snippet": item.get("text", ""),
                }
                for item in res.get("results", [])[:max_results]
            ]
            if results:
                return {"provider": "exa", "results": results}
        except Exception as exc:
            errors.append(f"exa: {exc}")

    if CONFIG.serper_key:
        try:
            res = _http_post_json(
                "https://google.serper.dev/search",
                {"q": query, "num": max_results},
                headers={"X-API-KEY": CONFIG.serper_key},
            )
            results = [
                {
                    "title": item.get("title", ""),
                    "url": item.get("link", ""),
                    "snippet": item.get("snippet", ""),
                }
                for item in res.get("organic", [])[:max_results]
            ]
            if results:
                return {"provider": "serper", "results": results}
        except Exception as exc:
            errors.append(f"serper: {exc}")

    if CONFIG.serpapi_key:
        try:
            qs = urllib.parse.urlencode({"q": query, "api_key": CONFIG.serpapi_key, "num": max_results})
            res = _http_get_json(f"https://serpapi.com/search.json?{qs}")
            results = [
                {
                    "title": item.get("title", ""),
                    "url": item.get("link", ""),
                    "snippet": item.get("snippet", ""),
                }
                for item in res.get("organic_results", [])[:max_results]
            ]
            if results:
                return {"provider": "serpapi", "results": results}
        except Exception as exc:
            errors.append(f"serpapi: {exc}")

    return {"provider": "none", "results": [], "errors": errors}


def scrape_url(url: str) -> dict[str, Any]:
    """Scrape a single URL using Firecrawl."""
    if not CONFIG.firecrawl_key:
        return {"error": "Firecrawl API key missing"}
    try:
        res = _http_post_json(
            "https://api.firecrawl.dev/v1/scrape",
            {"url": url, "formats": ["markdown"]},
            headers={"Authorization": f"Bearer {CONFIG.firecrawl_key}"},
        )
        data = res.get("data", {})
        return {
            "url": url,
            "title": data.get("metadata", {}).get("title", ""),
            "markdown": (data.get("markdown", "") or "")[:4000],
        }
    except Exception as exc:
        return {"url": url, "error": str(exc)}


def get_stock_quote(symbol: str) -> dict[str, Any]:
    """Fetch stock quote via Finnhub."""
    if not CONFIG.finnhub_key:
        return {"error": "Finnhub API key missing"}
    qs = urllib.parse.urlencode({"symbol": symbol.upper(), "token": CONFIG.finnhub_key})
    return _http_get_json(f"https://finnhub.io/api/v1/quote?{qs}")


def get_weather(city: str) -> dict[str, Any]:
    """Fetch current weather via OpenWeatherMap."""
    if not CONFIG.openweather_key:
        return {"error": "OpenWeatherMap API key missing"}
    qs = urllib.parse.urlencode({"q": city, "appid": CONFIG.openweather_key, "units": "imperial"})
    return _http_get_json(f"https://api.openweathermap.org/data/2.5/weather?{qs}")


def get_movie_info(title: str, year: Optional[str] = None) -> dict[str, Any]:
    """Fetch movie details via OMDb."""
    if not CONFIG.omdb_key:
        return {"error": "OMDb API key missing"}
    params: dict[str, str] = {"t": title, "apikey": CONFIG.omdb_key}
    if year:
        params["y"] = year
    qs = urllib.parse.urlencode(params)
    return _http_get_json(f"https://www.omdbapi.com/?{qs}")


def get_sports_fixtures(league_id: int, season: int) -> dict[str, Any]:
    """Fetch fixtures via API-Sports."""
    if not CONFIG.api_sports_key:
        return {"error": "API-Sports API key missing"}
    qs = urllib.parse.urlencode({"league": league_id, "season": season})
    return _http_get_json(
        f"https://v3.football.api-sports.io/fixtures?{qs}",
        headers={"x-apisports-key": CONFIG.api_sports_key},
    )


async def run_call_sequence(send_dtmf_fn, speak_fn) -> None:
    """Execute call timing: 20s pause after connect -> DTMF 1 -> 7s delay -> Kore greeting."""
    logger.info(
        "Call connected. Pausing %s seconds before sending DTMF %s.",
        CONFIG.dtmf_pause_sec,
        CONFIG.dtmf_digit,
    )
    await asyncio.sleep(CONFIG.dtmf_pause_sec)

    logger.info("Sending DTMF digit %s.", CONFIG.dtmf_digit)
    await send_dtmf_fn(CONFIG.dtmf_digit)

    logger.info("Waiting %s seconds after DTMF before greeting.", CONFIG.post_dtmf_greeting_delay_sec)
    await asyncio.sleep(CONFIG.post_dtmf_greeting_delay_sec)

    logger.info("Speaking greeting with voice=%s.", CONFIG.voice_name)
    await speak_fn(f"Hello, this is {CONFIG.voice_name}. How can I help you today?")


async def _run_service_loop() -> None:
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    loaded_keys = {
        "finnhub": bool(CONFIG.finnhub_key),
        "tavily": bool(CONFIG.tavily_key),
        "exa": bool(CONFIG.exa_key),
        "serper": bool(CONFIG.serper_key),
        "firecrawl": bool(CONFIG.firecrawl_key),
        "serpapi": bool(CONFIG.serpapi_key),
        "openweather": bool(CONFIG.openweather_key),
        "api_sports": bool(CONFIG.api_sports_key),
        "omdb": bool(CONFIG.omdb_key),
        "livekit": bool(CONFIG.livekit_url),
        "google": bool(CONFIG.google_api_key),
        "tool_server": bool(CONFIG.tool_server_url),
    }
    logger.info(
        "Kore standby service running (voice=%s, model=%s, keys=%s)",
        CONFIG.voice_name,
        CONFIG.model_name,
        loaded_keys,
    )
    await stop_event.wait()
    logger.info("Kore standby service shutting down cleanly.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Kore voice assistant entrypoint")
    parser.add_argument("command", nargs="?", default="status", choices=["status", "start"])
    args = parser.parse_args()

    print(f"Kore initialized with voice={CONFIG.voice_name}, model={CONFIG.model_name}")
    if args.command == "start":
        asyncio.run(_run_service_loop())


if __name__ == "__main__":
    main()
