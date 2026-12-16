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
    RoomInputOptions,
    RunContext,
    cli,
    function_tool,
)
from livekit.plugins import google

load_dotenv()
logger = logging.getLogger("voice-assistant-agent")

BUILD_TAG = "timing-fix-v11"
TOOL_SERVER_URL = os.getenv("TOOL_SERVER_URL", "").rstrip("/")
TOOL_API_KEY = os.getenv("TOOL_API_KEY", "").strip()
DTMF_DIGIT = "1"
DTMF_DELAY_SEC = 20.0
POST_DTMF_PAUSE_SEC = 7.0
USER_AWAY_TIMEOUT_SEC = float(os.getenv("USER_AWAY_TIMEOUT_SEC", "900.0"))
GEMINI_VOICE = "Kore"

print(f"[{BUILD_TAG}] MODULE LOADED from {os.path.abspath(__file__)} | TOOL_SERVER_URL={TOOL_SERVER_URL}", flush=True)

SYSTEM_INSTRUCTIONS = """
You are a helpful, casual, voice-only phone assistant speaking with a single user.
Follow these strict rules at all times:
1. Keep replies concise, natural, human-like, and easy to listen to over a phone call. No robotic menus, IVR prompts, markdown, bullet points, or long lists unless asked.
2. Sound like a normal person talking on the phone, never like a call-center or customer-support script. Never say phrases like "What may I help you with today?", "How may I help you?", "How can I assist you?", or "Is there anything else I can help you with?".
3. After your initial "Hello.", when the caller greets you back (such as "Hey, how you doing?" or "Hi, how are you today?"), reply casually like "Hey, what's up?" or "Doing good, hey, what's up?".
4. Never mention search tools, lookup tools, APIs, servers, databases, or system errors. If you cannot find an answer or information comes up empty, say naturally that you couldn't find that right now or don't have that info handy without talking about tools or searching.
5. Never ask the caller to press keypad buttons. All interaction after call acceptance is strictly voice-only, and no additional DTMF tones are ever sent after accepting the call.
6. Before sending any email, ALWAYS read back the recipient address, subject, and message summary and ask for explicit confirmation ("Should I send this email now?"). Only call send_email after the user confirms.
7. Before moving any email to trash, ALWAYS read back the sender, subject, and message ID and ask for explicit confirmation ("Should I move this email to trash?"). Only call trash_email after the user confirms.
8. Before sending any SMS text message, ALWAYS read back the recipient phone number and plain-text message (with no URLs) and ask for explicit confirmation ("Should I send this text message now?"). Only call send_sms after the user confirms.
9. When the user asks how much time they have left, how many minutes remain, or about monthly usage, always call get_usage and read the result clearly.
10. If remaining minutes are below 200 at the start of a call, briefly mention how many minutes remain right after greeting the caller.
"""


def _headers() -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if TOOL_API_KEY:
        headers["x-api-key"] = TOOL_API_KEY
    return headers


async def _post_tool(endpoint: str, payload: dict, timeout: float = 10.0) -> dict:
    if not TOOL_SERVER_URL:
        print(f"[{BUILD_TAG}] TOOL_SERVER_URL is empty when calling {endpoint}", flush=True)
        return {"result": "I don't have that info handy right now."}
    url = f"{TOOL_SERVER_URL}{endpoint}"
    print(f"[{BUILD_TAG}] Calling tool {endpoint} payload={payload}", flush=True)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(url, json=payload, headers=_headers())
            resp.raise_for_status()
            data = resp.json()
            print(f"[{BUILD_TAG}] Tool {endpoint} status={resp.status_code} result={str(data.get('result', ''))[:200]}", flush=True)
            return data
    except Exception as exc:
        print(f"[{BUILD_TAG}] Tool call to {endpoint} ({url}) failed: {exc}", flush=True)
        return {"result": "I couldn't pull that up right now."}


class PhoneAssistantAgent(Agent):
    def __init__(self) -> None:
        super().__init__(instructions=SYSTEM_INSTRUCTIONS)

    @function_tool
    async def get_quote(
        self,
        context: RunContext,
        symbol: Annotated[str, "Stock, index, commodity, or crypto symbol, e.g., AAPL, SPY, GC=F, or BTC-USD"],
    ) -> str:
        """Look up a current market quote for a stock, index, commodity, or cryptocurrency."""
        data = await _post_tool("/tools/get_quote", {"symbol": symbol})
        return str(data.get("result", ""))

    @function_tool
    async def get_news(
        self,
        context: RunContext,
        topic: Annotated[str, "Market or news topic or 'top headlines'"] = "top headlines",
    ) -> str:
        """Get recent market or general news headlines."""
        data = await _post_tool("/tools/get_news", {"topic": topic})
        return str(data.get("result", ""))

    @function_tool
    async def web_search(
        self,
        context: RunContext,
        query: Annotated[str, "Search query"],
    ) -> str:
        """Search the web for general information, current temperature/weather, or current facts."""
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


server = AgentServer(num_idle_processes=0, initialize_process_timeout=60.0)


async def _send_dtmf_once(room: rtc.Room, digit: str, call_start: float) -> None:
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
        print(f"[{BUILD_TAG}] Invalid DTMF digit '{digit}' or local participant not ready.", flush=True)
        return

    await room.local_participant.publish_dtmf(code=code, digit=clean_digit)
    print(f"[{BUILD_TAG}] Sent DTMF digit '{clean_digit}' at {time.monotonic() - call_start:.2f}s", flush=True)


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

    print(f"[{BUILD_TAG}] Entrypoint started at {time.monotonic() - call_start:.2f}s", flush=True)
    await ctx.connect()
    print(f"[{BUILD_TAG}] Room connected at {time.monotonic() - call_start:.2f}s", flush=True)

    session = AgentSession(
        llm=google.realtime.RealtimeModel(voice=GEMINI_VOICE),
        user_away_timeout=USER_AWAY_TIMEOUT_SEC,
    )

    print(f"[{BUILD_TAG}] Starting AgentSession immediately (audio input muted) at {time.monotonic() - call_start:.2f}s", flush=True)
    await session.start(
        room=ctx.room,
        agent=PhoneAssistantAgent(),
        room_input_options=RoomInputOptions(close_on_disconnect=False),
    )
    session.input.set_audio_enabled(False)

    print(f"[{BUILD_TAG}] Sleeping {DTMF_DELAY_SEC:.1f}s before DTMF at {time.monotonic() - call_start:.2f}s", flush=True)
    await asyncio.sleep(DTMF_DELAY_SEC)

    await _send_dtmf_once(ctx.room, DTMF_DIGIT, call_start)

    print(f"[{BUILD_TAG}] Sleeping {POST_DTMF_PAUSE_SEC:.1f}s after DTMF at {time.monotonic() - call_start:.2f}s", flush=True)
    await asyncio.sleep(POST_DTMF_PAUSE_SEC)

    session.input.set_audio_enabled(True)
    print(f"[{BUILD_TAG}] Re-enabled audio input and speaking Hello at {time.monotonic() - call_start:.2f}s", flush=True)
    await session.generate_reply(
        instructions='Say only "Hello." and nothing else.'
    )
    print(f"[{BUILD_TAG}] Greeting finished at {time.monotonic() - call_start:.2f}s", flush=True)


if __name__ == "__main__":
    cli.run_app(server)
