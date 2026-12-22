import asyncio
import logging
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx
from dotenv import load_dotenv
from livekit import api, rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    RunContext,
    cli,
    function_tool,
)
from livekit.plugins import google

load_dotenv()

logger = logging.getLogger("voice-assistant-agent")
logger.setLevel(logging.INFO)

TOOL_SERVER_URL = os.getenv("TOOL_SERVER_URL", "").rstrip("/")
TOOL_API_KEY = os.getenv("TOOL_API_KEY", "").strip()

DTMF_DELAY_SEC = float(os.getenv("DTMF_DELAY_SEC", "20.0"))
DTMF_DIGIT = (os.getenv("DTMF_DIGIT", "1").strip()[:1] or "1")
POST_DTMF_PAUSE_SEC = float(os.getenv("POST_DTMF_PAUSE_SEC", "7.0"))
TOTAL_STARTUP_BUDGET_SEC = float(os.getenv("TOTAL_STARTUP_BUDGET_SEC", "27.0"))

LA_TZ = ZoneInfo("America/Los_Angeles")

DTMF_CODE_MAP = {
    "0": 0,
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "*": 10,
    "#": 11,
}


def _build_system_instructions() -> str:
    now_la = datetime.now(LA_TZ).strftime("%A, %B %d, %Y at %I:%M %p %Z")
    return f"""You are Cora, a laid-back, natural phone assistant talking to someone on a call.
Current California time: {now_la}. Always use America/Los_Angeles time unless the caller asks for another place.

Style rules:
- Talk casual and direct, like a real person on the phone.
- Never say "How may I help you today?" or "How may I assist you today?".
- Never say the words "web search" or mention internal tools, APIs, servers, or endpoints.
- Keep answers short and easy to hear on a phone line.
- For live prices like Bitcoin or stocks, always call get_quote first.
- For current time or dates, use get_time or the California time above.
- For recent headlines, call get_news. For general lookups, call web_lookup.
- For call usage totals, call get_usage.
- For reading inbox emails, call read_emails.
- For reading spam emails, call read_spam_emails.
- For sending email, always confirm recipient, subject, and summary first, then call send_email.
- For trashing emails, always confirm sender, subject, and message ID first, then call trash_emails.
- For texts/SMS, say texts aren't hooked up yet unless asked about status.
"""


async def _post_tool(path: str, payload: dict, timeout: float = 10.0) -> dict:
    if not TOOL_SERVER_URL:
        return {"result": "Live lookup isn't set up right now."}
    url = f"{TOOL_SERVER_URL}{path}"
    headers = {"Content-Type": "application/json"}
    if TOOL_API_KEY:
        headers["x-api-key"] = TOOL_API_KEY
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict):
                return data
            return {"result": str(data)}
    except Exception as exc:
        logger.warning("Tool call to %s failed: %s", path, exc)
        return {"result": "Couldn't pull that info right now."}


class CoraPhoneAgent(Agent):
    def __init__(self) -> None:
        super().__init__(instructions=_build_system_instructions())

    @function_tool
    async def get_quote(self, context: RunContext, symbol: str) -> str:
        """Look up a live stock or crypto price such as BTC-USD or AAPL."""
        normalized = symbol.strip().upper()
        if normalized in ("BTC", "BITCOIN", "BTCUSD", "BTC/USD"):
            normalized = "BTC-USD"
        data = await _post_tool("/tools/get_quote", {"symbol": normalized})
        return str(data.get("result") or data.get("summary") or "")

    @function_tool
    async def get_time(self, context: RunContext, location: str = "America/Los_Angeles") -> str:
        """Get the current local date and time in California or another location."""
        data = await _post_tool("/tools/get_time", {"location": location, "tz_name": "America/Los_Angeles"})
        return str(data.get("result") or data.get("summary") or "")

    @function_tool
    async def web_lookup(self, context: RunContext, query: str) -> str:
        """Look up current facts, answers, or general info."""
        data = await _post_tool("/tools/web_search", {"query": query})
        return str(data.get("result") or data.get("summary") or "")

    @function_tool
    async def get_news(self, context: RunContext, query: str = "", category: str = "") -> str:
        """Get recent news headlines."""
        data = await _post_tool("/tools/get_news", {"query": query, "category": category})
        return str(data.get("result") or data.get("summary") or "")

    @function_tool
    async def get_fx(self, context: RunContext, query: str = "", base: str = "USD", quote: str = "EUR") -> str:
        """Get a currency exchange rate."""
        data = await _post_tool("/tools/get_fx", {"query": query, "base": base, "quote": quote})
        return str(data.get("result") or data.get("summary") or "")

    @function_tool
    async def get_holidays(self, context: RunContext, country_code: str = "US", year: int = 2026) -> str:
        """Get holiday dates for a country and year."""
        data = await _post_tool("/tools/get_holidays", {"query": "", "country_code": country_code, "year": year})
        return str(data.get("result") or data.get("summary") or "")

    @function_tool
    async def get_earthquakes(self, context: RunContext, location: str = "California", days: int = 7) -> str:
        """Get recent earthquakes."""
        data = await _post_tool("/tools/get_earthquakes", {"query": location, "location": location, "days": days})
        return str(data.get("result") or data.get("summary") or "")

    @function_tool
    async def lookup_business(self, context: RunContext, query: str) -> str:
        """Look up a business or agency phone number, address, or contact info."""
        data = await _post_tool("/tools/lookup_business", {"query": query})
        return str(data.get("result") or data.get("summary") or "")

    @function_tool
    async def lookup_media(self, context: RunContext, query: str) -> str:
        """Look up music, albums, bands, or movies."""
        data = await _post_tool("/tools/lookup_media", {"query": query})
        return str(data.get("result") or data.get("summary") or "")

    @function_tool
    async def get_weather(self, context: RunContext, location: str) -> str:
        """Get current weather for a city or location."""
        data = await _post_tool("/tools/get_weather", {"location": location, "query": location})
        return str(data.get("result") or data.get("summary") or "")

    @function_tool
    async def get_sports_scores(self, context: RunContext, query: str, league: str = "") -> str:
        """Get sports scores or schedules."""
        data = await _post_tool("/tools/get_sports_scores", {"query": query, "league": league})
        return str(data.get("result") or data.get("summary") or "")

    @function_tool
    async def get_price(self, context: RunContext, query: str) -> str:
        """Look up product, grocery, or vehicle pricing."""
        data = await _post_tool("/tools/get_price", {"query": query})
        return str(data.get("result") or data.get("summary") or "")

    @function_tool
    async def get_distance(self, context: RunContext, origin: str, destination: str) -> str:
        """Get distance and travel time between two places."""
        data = await _post_tool("/tools/get_distance", {"origin": origin, "destination": destination})
        return str(data.get("result") or data.get("summary") or "")

    @function_tool
    async def lookup_medication(self, context: RunContext, query: str) -> str:
        """Look up medication uses, warnings, or label information."""
        data = await _post_tool("/tools/lookup_medication", {"query": query})
        return str(data.get("result") or data.get("summary") or "")

    @function_tool
    async def get_usage(self, context: RunContext) -> str:
        """Check monthly call minutes used and remaining."""
        data = await _post_tool("/tools/get_usage", {})
        return str(data.get("result") or data.get("summary") or "")

    @function_tool
    async def read_emails(self, context: RunContext, max_results: int = 5, query: str = "is:unread") -> str:
        """Read recent emails from Gmail."""
        data = await _post_tool("/tools/read_emails", {"max_results": max_results, "query": query})
        return str(data.get("result") or data.get("summary") or "")

    @function_tool
    async def read_spam_emails(self, context: RunContext, max_results: int = 5, query: str = "") -> str:
        """Read recent emails from the Gmail Spam folder."""
        data = await _post_tool("/tools/read_spam_emails", {"max_results": max_results, "query": query})
        return str(data.get("result") or data.get("summary") or "")

    @function_tool
    async def send_email(self, context: RunContext, to: str, subject: str, body: str) -> str:
        """Send an email via Gmail after explicit confirmation."""
        data = await _post_tool("/tools/send_email", {"to": to, "subject": subject, "body": body})
        return str(data.get("result") or data.get("summary") or "")

    @function_tool
    async def trash_emails(
        self,
        context: RunContext,
        message_id: str = "",
        message_ids: list[str] | None = None,
        query: str = "",
        max_results: int = 10,
    ) -> str:
        """Move one or more Gmail messages to trash after explicit confirmation."""
        payload = {
            "message_id": message_id,
            "message_ids": message_ids or [],
            "query": query,
            "max_results": max_results,
        }
        data = await _post_tool("/tools/trash_emails", payload)
        return str(data.get("result") or data.get("summary") or "")


server = AgentServer()


async def _dispatch_dtmf_once(ctx: JobContext) -> None:
    digit = DTMF_DIGIT
    code = DTMF_CODE_MAP.get(digit, 1)
    room = ctx.room
    sip_participant = None
    for p in room.remote_participants.values():
        if p.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
            sip_participant = p
            break

    lk_url = os.getenv("LIVEKIT_URL", "").strip()
    api_key = os.getenv("LIVEKIT_API_KEY", "").strip()
    api_secret = os.getenv("LIVEKIT_API_SECRET", "").strip()
    if lk_url and api_key and api_secret and sip_participant and room.name:
        try:
            lk_api = api.LiveKitAPI(url=lk_url, api_key=api_key, api_secret=api_secret)
            try:
                await lk_api.sip.send_dtmf(
                    api.SendDTMFRequest(
                        room_name=room.name,
                        participant_identity=sip_participant.identity,
                        digit=digit,
                    )
                )
                logger.info("Sent DTMF '%s' via SIP API to %s", digit, sip_participant.identity)
                return
            finally:
                await lk_api.aclose()
        except Exception as exc:
            logger.warning("SIP API DTMF fallback to publish_dtmf: %s", exc)

    if room.local_participant is not None:
        await room.local_participant.publish_dtmf(code=code, digit=digit)
        logger.info("Published DTMF '%s' via local_participant", digit)


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    start_ts = time.monotonic()
    await ctx.connect()

    # Restore early AgentSession + session.start() ordering (matching prior working backups)
    # while keeping the non-negotiable 27s startup gate (20.0s DTMF delay + 7.0s pause).
    session = AgentSession(
        llm=google.realtime.RealtimeModel(
            voice="Kore",
        )
    )
    await session.start(
        agent=CoraPhoneAgent(),
        room=ctx.room,
    )

    # Brief SIP participant check before DTMF delay
    if not ctx.room.remote_participants:
        try:
            await asyncio.wait_for(ctx.wait_for_participant(), timeout=1.5)
        except asyncio.TimeoutError:
            pass

    elapsed_before_dtmf = time.monotonic() - start_ts
    remaining_before_dtmf = max(0.0, DTMF_DELAY_SEC - elapsed_before_dtmf)
    if remaining_before_dtmf > 0:
        await asyncio.sleep(remaining_before_dtmf)

    try:
        await _dispatch_dtmf_once(ctx)
    except Exception as exc:
        logger.warning("DTMF dispatch failed: %s", exc)

    await asyncio.sleep(max(0.0, POST_DTMF_PAUSE_SEC))

    elapsed_total = time.monotonic() - start_ts
    if elapsed_total < TOTAL_STARTUP_BUDGET_SEC:
        await asyncio.sleep(TOTAL_STARTUP_BUDGET_SEC - elapsed_total)

    async def _log_usage() -> None:
        duration_sec = max(0.0, time.monotonic() - start_ts)
        minutes = round(duration_sec / 60.0, 2)
        await _post_tool("/tools/log_call", {"minutes": minutes, "duration_minutes": minutes})

    ctx.add_shutdown_callback(_log_usage)

    if ctx.room.connection_state == rtc.ConnectionState.CONN_CONNECTED:
        await session.generate_reply(
            instructions="Greet the caller briefly and casually in one short sentence, without saying 'How may I help you today?'."
        )


if __name__ == "__main__":
    cli.run_app(server)
