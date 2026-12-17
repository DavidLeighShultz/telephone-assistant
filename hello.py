import asyncio
import json
import logging
import os
from typing import Any, Dict, Optional

import httpx
from dotenv import load_dotenv
from livekit import agents, rtc
from livekit.agents import Agent, AgentSession, JobContext, WorkerOptions, cli
from livekit.agents.llm import function_tool
from livekit.plugins import google

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("voice-assistant")

TOOL_SERVER_URL = os.getenv("TOOL_SERVER_URL", "https://telephone-assistant-tools.fly.dev").rstrip("/")
DEFAULT_TIMEZONE = os.getenv("DEFAULT_TIMEZONE", "America/Los_Angeles")
DEFAULT_NEWS_LEAN = os.getenv("DEFAULT_NEWS_LEAN", "conservative")

DTMF_PAUSE_SEC = float(os.getenv("DTMF_PAUSE_SEC", "20.0"))
GREETING_DELAY_SEC = float(os.getenv("GREETING_DELAY_SEC", "7.0"))
TOOL_TIMEOUT_SEC = float(os.getenv("TOOL_TIMEOUT_SEC", "6.0"))

SYSTEM_INSTRUCTIONS = """You are a fast, direct, helpful voice assistant on a phone call.
Keep spoken responses concise, clear, and natural for audio without markdown symbols or long lists.
Default to the America/Los_Angeles timezone unless another city or timezone is requested.
For political news, default to conservative and MAGA-friendly sources unless the user explicitly asks for liberal or mainstream sources.
When giving medication information, summarize key points clearly and briefly note that it is informational and not a substitute for a doctor or pharmacist.
"""


async def _call_tool_server(endpoint: str, payload: Dict[str, Any]) -> str:
    url = f"{TOOL_SERVER_URL}{endpoint}"
    try:
        async with httpx.AsyncClient(timeout=TOOL_TIMEOUT_SEC) as client:
            resp = await client.post(url, json=payload)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict):
                    return str(data.get("summary") or json.dumps(data))
                return str(data)
            return f"Tool request returned status {resp.status_code}."
    except Exception as exc:
        logger.warning("Tool call failed for %s: %s", endpoint, exc)
        return "I could not reach the tool service right now."


class VoiceAssistant(Agent):
    def __init__(self) -> None:
        super().__init__(instructions=SYSTEM_INSTRUCTIONS)

    @function_tool(description="Get the current local time and date for a city, state, or timezone, defaulting to America/Los_Angeles.")
    async def get_time(self, location: Optional[str] = None, tz_name: Optional[str] = None) -> str:
        return await _call_tool_server(
            "/tools/get_time",
            {
                "query": location or tz_name or DEFAULT_TIMEZONE,
                "location": location,
                "tz_name": tz_name or (None if location else DEFAULT_TIMEZONE),
            },
        )

    @function_tool(description="Convert units such as temperature, length, weight, volume, or speed.")
    async def convert_units(
        self,
        query: str = "",
        value: Optional[float] = None,
        from_unit: Optional[str] = None,
        to_unit: Optional[str] = None,
    ) -> str:
        return await _call_tool_server(
            "/tools/convert_units",
            {
                "query": query,
                "value": value,
                "from_unit": from_unit,
                "to_unit": to_unit,
            },
        )

    @function_tool(
        description=(
            "Get news headlines for politics, markets, local cities/towns, space launches, or general topics. "
            "Defaults to conservative/MAGA-friendly lean for politics unless liberal or mainstream is requested."
        )
    )
    async def get_news(
        self,
        query: str = "",
        category: Optional[str] = None,
        lean: Optional[str] = None,
        location: Optional[str] = None,
    ) -> str:
        return await _call_tool_server(
            "/tools/get_news",
            {
                "query": query,
                "category": category,
                "lean": lean or DEFAULT_NEWS_LEAN,
                "location": location,
            },
        )

    @function_tool(description="Get current currency exchange rates between two currencies such as USD, EUR, or JPY.")
    async def get_fx(self, query: str = "", base: Optional[str] = None, quote: Optional[str] = None) -> str:
        return await _call_tool_server(
            "/tools/get_fx",
            {
                "query": query,
                "base": base,
                "quote": quote,
            },
        )

    @function_tool(description="Get public holiday dates for a country code and year.")
    async def get_holidays(self, country_code: str = "US", year: Optional[int] = None) -> str:
        return await _call_tool_server(
            "/tools/get_holidays",
            {
                "query": f"{country_code} holidays {year or ''}".strip(),
                "country_code": country_code,
                "year": year,
            },
        )

    @function_tool(description="Get recent earthquake reports by location, minimum magnitude, or recent days.")
    async def get_earthquakes(
        self,
        query: str = "",
        location: Optional[str] = None,
        min_magnitude: Optional[float] = None,
        days: Optional[int] = None,
    ) -> str:
        return await _call_tool_server(
            "/tools/get_earthquakes",
            {
                "query": query,
                "location": location,
                "min_magnitude": min_magnitude,
                "days": days,
                "tz_name": DEFAULT_TIMEZONE,
            },
        )

    @function_tool(description="Look up address, phone number, and public contact email for a business, company, or agency.")
    async def lookup_business(self, query: str) -> str:
        return await _call_tool_server(
            "/tools/lookup_business",
            {"query": query},
        )

    @function_tool(description="Look up music albums, artists, tracks, movies, actors, or characters.")
    async def lookup_media(self, query: str) -> str:
        return await _call_tool_server(
            "/tools/lookup_media",
            {"query": query},
        )

    @function_tool(description="Calculate driving distance and duration or straight-line distance between two places.")
    async def get_distance(self, query: str = "", origin: Optional[str] = None, destination: Optional[str] = None) -> str:
        return await _call_tool_server(
            "/tools/get_distance",
            {
                "query": query,
                "origin": origin,
                "destination": destination,
            },
        )

    @function_tool(description="Look up official drug label information including indications, warnings, and side effects.")
    async def lookup_medication(self, query: str) -> str:
        return await _call_tool_server(
            "/tools/lookup_medication",
            {"query": query},
        )

    @function_tool(description="Search the web for technical topics like electronics, electricity, chemistry, or general facts.")
    async def web_search(self, query: str) -> str:
        return await _call_tool_server(
            "/tools/web_search",
            {"query": query},
        )


async def _send_dtmf_one(ctx: JobContext) -> None:
    try:
        local_participant = ctx.room.local_participant
        if hasattr(local_participant, "publish_dtmf"):
            await local_participant.publish_dtmf(code=1, digit="1")
            logger.info("Sent DTMF digit 1 after %.1fs pause", DTMF_PAUSE_SEC)
            return
    except Exception as exc:
        logger.warning("publish_dtmf attempt failed: %s", exc)

    try:
        payload = json.dumps({"type": "dtmf", "digit": "1"}).encode("utf-8")
        await ctx.room.local_participant.publish_data(payload, reliable=True)
        logger.info("Published DTMF 1 data packet after %.1fs pause", DTMF_PAUSE_SEC)
    except Exception as exc:
        logger.warning("publish_data DTMF fallback failed: %s", exc)


async def entrypoint(ctx: JobContext) -> None:
    logger.info("[timing-fix-v15-en-nobvc] Starting entrypoint with TOOL_SERVER_URL=%s", TOOL_SERVER_URL)
    await ctx.connect(auto_subscribe=agents.AutoSubscribe.AUDIO_ONLY)

    session = AgentSession(
        llm=google.beta.realtime.RealtimeModel(
            model="gemini-2.5-flash-native-audio-preview-09-2025",
            voice="Puck",
        ),
    )

    await session.start(
        room=ctx.room,
        agent=VoiceAssistant(),
    )

    logger.info("Pausing %.1f seconds before sending DTMF 1...", DTMF_PAUSE_SEC)
    await asyncio.sleep(DTMF_PAUSE_SEC)
    await _send_dtmf_one(ctx)

    logger.info("Waiting %.1f seconds before greeting...", GREETING_DELAY_SEC)
    await asyncio.sleep(GREETING_DELAY_SEC)
    await session.generate_reply(
        instructions="Greet the caller briefly and ask how you can help today."
    )


if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            agent_name="voice-assistant",
        )
    )
