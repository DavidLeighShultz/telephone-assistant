import asyncio
import logging
import os
import time
from typing import Annotated

import httpx
from dotenv import load_dotenv
from livekit import rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    RunContext,
    cli,
    function_tool,
)
from livekit.plugins import deepgram, google, silero

load_dotenv()
logger = logging.getLogger("voice-assistant-agent")

TOOL_SERVER_URL = os.getenv("TOOL_SERVER_URL", "").rstrip("/")
TOOL_API_KEY = os.getenv("TOOL_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
SECURUS_DTMF_DIGIT = os.getenv("SECURUS_DTMF_DIGIT", "1").strip()
SECURUS_DTMF_DELAY_SEC = float(os.getenv("SECURUS_DTMF_DELAY_SEC", "6.0"))

SYSTEM_INSTRUCTIONS = """
You are a helpful, voice-only phone assistant speaking with a single user.
Follow these strict rules at all times:
1. Keep replies concise, natural, human-like, and easy to listen to over a phone call. No robotic menus, IVR prompts, markdown, bullet points, or long lists unless asked.
2. Never ask the caller to press keypad buttons. All interaction after call acceptance is strictly voice-only, and no additional DTMF tones are ever sent after accepting the call.
3. Before sending any email, ALWAYS read back the recipient address, subject, and message summary and ask for explicit confirmation ("Should I send this email now?"). Only call send_email after the user confirms.
4. Before moving any email to trash, ALWAYS read back the sender, subject, and message ID and ask for explicit confirmation ("Should I move this email to trash?"). Only call trash_email after the user confirms.
5. Before sending any SMS text message, ALWAYS read back the recipient phone number and plain-text message (with no URLs) and ask for explicit confirmation ("Should I send this text message now?"). Only call send_sms after the user confirms.
6. When the user asks how much time they have left, how many minutes remain, or about monthly usage, always call get_usage and read the result clearly.
7. If remaining minutes are below 200 at the start of a call, briefly mention how many minutes remain right after greeting the caller.
"""


def _headers() -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if TOOL_API_KEY:
        headers["x-api-key"] = TOOL_API_KEY
    return headers


async def _post_tool(endpoint: str, payload: dict, timeout: float = 10.0) -> dict:
    if not TOOL_SERVER_URL:
        return {"result": "Tool server URL is not configured."}
    url = f"{TOOL_SERVER_URL}{endpoint}"
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(url, json=payload, headers=_headers())
            resp.raise_for_status()
            return resp.json()
    except Exception as exc:
        logger.warning("Tool call to %s failed: %s", endpoint, exc)
        return {"result": "Sorry, that tool is temporarily unavailable."}


class PhoneAssistantAgent(Agent):
    def __init__(self) -> None:
        super().__init__(instructions=SYSTEM_INSTRUCTIONS)

    @function_tool
    async def get_quote(
        self,
        context: RunContext,
        symbol: Annotated[str, "Stock ticker symbol, e.g., AAPL or GOOGL"],
    ) -> str:
        """Look up a current stock quote."""
        data = await _post_tool("/tools/get_quote", {"symbol": symbol})
        return str(data.get("result", ""))

    @function_tool
    async def get_weather(
        self,
        context: RunContext,
        location: Annotated[str, "City and state or location name"],
    ) -> str:
        """Look up current weather for a location."""
        data = await _post_tool("/tools/get_weather", {"location": location})
        return str(data.get("result", ""))

    @function_tool
    async def get_news(
        self,
        context: RunContext,
        topic: Annotated[str, "News topic or 'top headlines'"] = "top headlines",
    ) -> str:
        """Get recent news headlines."""
        data = await _post_tool("/tools/get_news", {"topic": topic})
        return str(data.get("result", ""))

    @function_tool
    async def web_search(
        self,
        context: RunContext,
        query: Annotated[str, "Search query"],
    ) -> str:
        """Search the web for general information or current facts."""
        data = await _post_tool("/tools/web_search", {"query": query})
        return str(data.get("result", ""))

    @function_tool
    async def read_emails(
        self,
        context: RunContext,
        max_results: Annotated[int, "Number of emails to read (1 to 10)"] = 5,
        query: Annotated[str, "Gmail search query, e.g. is:unread"] = "is:unread",
    ) -> str:
        """Read recent emails from Gmail."""
        data = await _post_tool(
            "/tools/read_emails", {"max_results": max_results, "query": query}
        )
        return str(data.get("result", ""))

    @function_tool
    async def send_email(
        self,
        context: RunContext,
        to: Annotated[str, "Recipient email address"],
        subject: Annotated[str, "Email subject line"],
        body: Annotated[str, "Email message body"],
    ) -> str:
        """Send an email via Gmail. Only call after the user explicitly confirms."""
        data = await _post_tool(
            "/tools/send_email", {"to": to, "subject": subject, "body": body}
        )
        return str(data.get("result", ""))

    @function_tool
    async def trash_email(
        self,
        context: RunContext,
        message_id: Annotated[str, "Gmail message ID returned by read_emails"],
    ) -> str:
        """Move a Gmail message to Trash. Only call after explicit user confirmation."""
        data = await _post_tool("/tools/trash_email", {"message_id": message_id})
        return str(data.get("result", ""))

    @function_tool
    async def send_sms(
        self,
        context: RunContext,
        phone: Annotated[str, "Recipient phone number in E.164 format, e.g. +15551234567"],
        message: Annotated[str, "Plain-text SMS message body with no URLs"],
    ) -> str:
        """Send an SMS text message. Only call after the user explicitly confirms."""
        data = await _post_tool(
            "/tools/send_sms", {"phone": phone, "message": message}
        )
        return str(data.get("result", ""))

    @function_tool
    async def read_sms(
        self,
        context: RunContext,
        max_results: Annotated[int, "Number of recent SMS messages to read (1 to 10)"] = 5,
    ) -> str:
        """Read recent incoming SMS messages forwarded from FlyNumber."""
        data = await _post_tool("/tools/read_sms", {"max_results": max_results})
        return str(data.get("result", ""))

    @function_tool
    async def get_usage(self, context: RunContext) -> str:
        """Check how many monthly minutes have been used and how many remain."""
        data = await _post_tool("/tools/get_usage", {})
        return str(data.get("result", ""))


server = AgentServer()


def prewarm(proc: JobProcess) -> None:
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


async def _send_dtmf_once(room: rtc.Room, digit: str) -> None:
    dtmf_code_map = {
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
    clean_digit = digit.strip()[:1]
    code = dtmf_code_map.get(clean_digit)
    if code is None or room.local_participant is None:
        logger.warning("Invalid DTMF digit '%s' or local participant not ready.", digit)
        return

    await room.local_participant.publish_dtmf(code=code, digit=clean_digit)
    logger.info("Sent DTMF digit '%s' once to accept call.", clean_digit)


@server.rtc_session(agent_name="voice-assistant")
async def entrypoint(ctx: JobContext) -> None:
    call_start = time.monotonic()
    logged_usage = False

    async def record_call_duration() -> None:
        nonlocal logged_usage
        if logged_usage:
            return
        logged_usage = True
        elapsed_minutes = max(0.1, (time.monotonic() - call_start) / 60.0)
        await _post_tool(
            "/tools/log_call", {"minutes": round(elapsed_minutes, 2)}, timeout=5.0
        )

    ctx.add_shutdown_callback(record_call_duration)

    await ctx.connect()

    if not ctx.room.remote_participants:
        try:
            await asyncio.wait_for(ctx.wait_for_participant(), timeout=15.0)
        except asyncio.TimeoutError:
            logger.info("No remote participant joined within 15s.")

    # Stay silent while Securus announcement plays, then send DTMF digit once
    if SECURUS_DTMF_DIGIT:
        await asyncio.sleep(max(0.0, SECURUS_DTMF_DELAY_SEC))
        await _send_dtmf_once(ctx.room, SECURUS_DTMF_DIGIT)

    session = AgentSession(
        vad=ctx.proc.userdata["vad"],
        stt=deepgram.STT(),
        llm=google.LLM(model=GEMINI_MODEL),
        tts=deepgram.TTS(),
    )

    await session.start(room=ctx.room, agent=PhoneAssistantAgent())

    usage_data = await _post_tool("/tools/get_usage", {}, timeout=5.0)
    remaining = usage_data.get("remaining_minutes")
    low_minutes_note = ""
    if isinstance(remaining, (int, float)) and remaining < 200:
        low_minutes_note = (
            f" Mention naturally that about {round(remaining, 1)} minutes remain this month."
        )

    await session.generate_reply(
        instructions=(
            f"Greet the caller naturally and briefly now that the call is connected.{low_minutes_note} "
            "Ask how you can help."
        )
    )


if __name__ == "__main__":
    cli.run_app(server)
