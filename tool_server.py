import os
from urllib.parse import quote_plus

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from gmail_helper import read_recent_emails, send_email_message, trash_email_message
from usage_tracker import add_minutes, get_usage

app = FastAPI(title="Voice Assistant Tool Server")

HTTP_TIMEOUT = httpx.Timeout(8.0, connect=4.0)
NEWS_API_KEY = os.getenv("NEWS_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
TEXTBELT_API_KEY = os.getenv("TEXTBELT_API_KEY", "textbelt").strip() or "textbelt"
FLYNUMBER_SMS_QUERY = os.getenv(
    "FLYNUMBER_SMS_QUERY", 'from:flynumber OR "9496200762" OR "949 620 0762"'
)

CRYPTO_IDS = {
    "BTC": "bitcoin",
    "BTC-USD": "bitcoin",
    "BTC/USD": "bitcoin",
    "BITCOIN": "bitcoin",
    "ETH": "ethereum",
    "ETH-USD": "ethereum",
    "ETH/USD": "ethereum",
    "ETHEREUM": "ethereum",
    "SOL": "solana",
    "SOL-USD": "solana",
    "SOL/USD": "solana",
    "SOLANA": "solana",
}


async def _fetch_crypto_quote(client: httpx.AsyncClient, raw_symbol: str, coin_id: str) -> str | None:
    resp = await client.get(
        "https://api.coingecko.com/api/v3/simple/price",
        params={"ids": coin_id, "vs_currencies": "usd"},
    )
    resp.raise_for_status()
    payload = resp.json()
    price = (payload.get(coin_id) or {}).get("usd")
    if price is None:
        return None
    return f"{raw_symbol} is trading around {price} US dollars."


async def _fetch_stooq_quote(client: httpx.AsyncClient, raw_symbol: str, stooq_ticker: str) -> str | None:
    url = f"https://stooq.com/q/l/?s={quote_plus(stooq_ticker)}&f=sd2t2ohlcv&h&e=csv"
    resp = await client.get(url)
    resp.raise_for_status()

    lines = [line.strip() for line in resp.text.splitlines() if line.strip()]
    if len(lines) < 2:
        return None

    parts = lines[1].split(",")
    close_price = parts[6] if len(parts) > 6 else "N/A"
    if close_price in ("N/D", "N/A", ""):
        return None
    return f"{raw_symbol} is trading around {close_price}."


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/tools/get_quote")
async def get_quote(request: Request):
    body = await request.json()
    symbol = str(body.get("symbol", "")).strip().upper()
    if not symbol:
        return JSONResponse({"result": "Please specify a stock, commodity, or crypto symbol."})

    try:
        async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
            if symbol in CRYPTO_IDS:
                quote = await _fetch_crypto_quote(client, symbol, CRYPTO_IDS[symbol])
                if quote:
                    return JSONResponse({"result": quote})
                return JSONResponse({"result": f"No live price available for {symbol} right now."})

            if symbol in ("GOLD", "XAU", "XAUUSD", "XAU/USD", "GC=F", "GC.F"):
                for ticker in ("xauusd", "gc.f"):
                    quote = await _fetch_stooq_quote(client, "Gold", ticker)
                    if quote:
                        return JSONResponse({"result": quote})
                return JSONResponse({"result": "No live price available for gold right now."})

            if symbol in (
                "WTI",
                "CRUDE",
                "CRUDE OIL",
                "WTI CRUDE",
                "WTI CRUDE OIL",
                "WEST TEXAS INTERMEDIATE",
                "CL=F",
                "CL.F",
                "CL",
            ):
                for ticker in ("cl.f", "cl"):
                    quote = await _fetch_stooq_quote(client, "WTI crude oil", ticker)
                    if quote:
                        return JSONResponse({"result": quote})
                return JSONResponse({"result": "No live price available for WTI crude oil right now."})

            stooq_symbol = symbol.lower() if "." in symbol.lower() else f"{symbol.lower()}.us"
            quote = await _fetch_stooq_quote(client, symbol, stooq_symbol)
            if quote:
                return JSONResponse({"result": quote})
            return JSONResponse({"result": f"No current price available for {symbol}."})
    except httpx.HTTPError:
        return JSONResponse({"result": f"I could not retrieve the quote for {symbol} right now."})


@app.post("/tools/get_weather")
async def get_weather(request: Request):
    body = await request.json()
    location = str(body.get("location", "")).strip()
    if not location:
        return JSONResponse({"result": "Please specify a city or location."})

    try:
        async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
            geo = await client.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": location, "count": 1, "language": "en", "format": "json"},
            )
            geo.raise_for_status()
            geo_data = geo.json().get("results") or []
            if not geo_data:
                return JSONResponse({"result": f"I couldn't find location {location}."})

            place = geo_data[0]
            lat, lon = place["latitude"], place["longitude"]
            place_name = place.get("name", location)

            wx = await client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,weather_code,wind_speed_10m",
                    "temperature_unit": "fahrenheit",
                    "wind_speed_unit": "mph",
                },
            )
            wx.raise_for_status()
            current = wx.json().get("current", {})
    except httpx.HTTPError:
        return JSONResponse({"result": f"Weather lookup for {location} timed out or failed."})

    temp = current.get("temperature_2m")
    wind = current.get("wind_speed_10m")
    return JSONResponse({
        "result": (
            f"In {place_name}, it is currently {temp} degrees Fahrenheit "
            f"with wind around {wind} miles per hour."
        )
    })


@app.post("/tools/get_news")
async def get_news(request: Request):
    body = await request.json()
    topic = str(body.get("topic", "top headlines")).strip()

    if not NEWS_API_KEY:
        return JSONResponse({
            "result": "News search is not configured yet because NEWS_API_KEY is missing."
        })

    try:
        async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
            if topic.lower() in ("top", "top headlines", "headlines", "general", ""):
                resp = await client.get(
                    "https://newsapi.org/v2/top-headlines",
                    params={"country": "us", "pageSize": 4, "apiKey": NEWS_API_KEY},
                )
            else:
                resp = await client.get(
                    "https://newsapi.org/v2/everything",
                    params={
                        "q": topic,
                        "pageSize": 4,
                        "sortBy": "publishedAt",
                        "language": "en",
                        "apiKey": NEWS_API_KEY,
                    },
                )
            resp.raise_for_status()
            articles = resp.json().get("articles", [])
    except httpx.HTTPError:
        return JSONResponse({"result": "Unable to fetch news headlines right now."})

    if not articles:
        return JSONResponse({"result": f"No recent news found for {topic}."})

    headlines = [
        f"{a.get('title', '').split(' - ')[0]}"
        for a in articles[:4]
        if a.get("title")
    ]
    return JSONResponse({"result": "Top headlines: " + "; ".join(headlines) + "."})


@app.post("/tools/web_search")
async def web_search(request: Request):
    body = await request.json()
    query = str(body.get("query", "")).strip()
    if not query:
        return JSONResponse({"result": "Please provide a search query."})

    try:
        async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
            if TAVILY_API_KEY:
                resp = await client.post(
                    "https://api.tavily.com/search",
                    json={
                        "api_key": TAVILY_API_KEY,
                        "query": query,
                        "max_results": 3,
                    },
                )
                resp.raise_for_status()
                items = resp.json().get("results", [])
                snippets = [
                    f"{r.get('title')}: {r.get('content', '')[:180]}"
                    for r in items[:3]
                ]
                if snippets:
                    return JSONResponse({"result": " ".join(snippets)})

            ddg = await client.get(
                "https://api.duckduckgo.com/",
                params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
            )
            ddg.raise_for_status()
            data = ddg.json()
            abstract = data.get("AbstractText") or data.get("Answer")
            if abstract:
                return JSONResponse({"result": abstract[:350]})
    except httpx.HTTPError:
        pass

    return JSONResponse({"result": f"I couldn't find a direct web summary for {query}."})


@app.post("/tools/read_emails")
async def read_emails(request: Request):
    body = await request.json()
    max_results = int(body.get("max_results", 5))
    query = str(body.get("query", "is:unread"))

    try:
        emails = read_recent_emails(max_results=max_results, query=query)
    except Exception as exc:
        return JSONResponse({"result": f"Error reading Gmail: {exc}"})

    if not emails:
        return JSONResponse({"result": "You have no matching emails."})

    summaries = []
    for idx, em in enumerate(emails, start=1):
        summaries.append(
            f"Email {idx} from {em['from']}: Subject '{em['subject']}'. "
            f"Preview: {em['snippet'][:140]}."
        )
    return JSONResponse({"result": " ".join(summaries)})


@app.post("/tools/send_email")
async def send_email(request: Request):
    body = await request.json()
    to = str(body.get("to", "")).strip()
    subject = str(body.get("subject", "")).strip()
    message_body = str(body.get("body", "")).strip()

    if not to or not subject or not message_body:
        raise HTTPException(
            status_code=400,
            detail="Missing required fields: 'to', 'subject', and 'body'.",
        )

    try:
        sent = send_email_message(to=to, subject=subject, body=message_body)
    except Exception as exc:
        return JSONResponse({"result": f"Failed to send email: {exc}"})

    return JSONResponse({"result": f"Email sent to {sent['to']} with subject '{sent['subject']}'."})


@app.post("/tools/trash_email")
async def trash_email(request: Request):
    body = await request.json()
    message_id = str(body.get("message_id", "")).strip()
    if not message_id:
        raise HTTPException(status_code=400, detail="Missing required field: 'message_id'.")

    try:
        trashed = trash_email_message(message_id=message_id)
    except Exception as exc:
        return JSONResponse({"result": f"Failed to move email to trash: {exc}"})

    return JSONResponse({"result": f"Moved email {trashed.get('id', message_id)} to trash."})


@app.post("/tools/send_sms")
async def send_sms(request: Request):
    body = await request.json()
    phone = str(body.get("phone", "")).strip()
    message = str(body.get("message", "")).strip()
    if not phone or not message:
        raise HTTPException(status_code=400, detail="Missing required fields: 'phone' and 'message'.")

    try:
        async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
            resp = await client.post(
                "https://textbelt.com/text",
                data={"phone": phone, "message": message, "key": TEXTBELT_API_KEY},
            )
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPError:
        return JSONResponse({"result": f"SMS request to {phone} failed due to a network error."})

    if data.get("success"):
        return JSONResponse({"result": f"Text message sent to {phone}."})

    error_msg = data.get("error", "Unable to send text message.")
    return JSONResponse({"result": f"Could not send text to {phone}: {error_msg}"})


@app.post("/tools/read_sms")
async def read_sms(request: Request):
    body = await request.json()
    max_results = int(body.get("max_results", 5))
    try:
        messages = read_recent_emails(max_results=max_results, query=FLYNUMBER_SMS_QUERY)
    except Exception as exc:
        return JSONResponse({"result": f"Error reading SMS messages: {exc}"})

    if not messages:
        return JSONResponse({"result": "You have no recent SMS messages."})

    summaries = []
    for idx, msg in enumerate(messages, start=1):
        summaries.append(f"Text {idx} from {msg['from']}: {msg['snippet'][:180]}.")
    return JSONResponse({"result": " ".join(summaries)})


@app.post("/tools/get_usage")
async def get_usage_tool(request: Request):
    info = get_usage()
    return JSONResponse({
        "result": (
            f"You have used {info['used_minutes']} minutes this month. "
            f"You have approximately {info['remaining_minutes']} minutes remaining "
            f"out of the {int(info['limit_minutes'])}-minute monthly limit."
        ),
        "remaining_minutes": info["remaining_minutes"],
        "used_minutes": info["used_minutes"],
    })


@app.post("/tools/log_call")
async def log_call(request: Request):
    body = await request.json()
    minutes = float(body.get("minutes", 0.0))
    info = add_minutes(minutes)
    return JSONResponse({"result": "ok", "usage": info})


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8080"))
    uvicorn.run(app, host="0.0.0.0", port=port)
