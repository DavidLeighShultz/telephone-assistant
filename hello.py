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
    RunContext,
    cli,
    function_tool,
)
from livekit.plugins import google

load_dotenv()
logger = logging.getLogger("voice-assistant-agent")

TOOL_SERVER_URL = os.getenv("TOOL_SERVER_URL", "").rstrip("/")
TOOL_API_KEY = os.getenv("TOOL_API_KEY", "").strip()
SECURUS_DTMF_DIGIT = os.getenv("SECURUS_DTMF_DIGIT", "1").strip()
SECURUS_DTMF_DELAY_SEC = float(os.getenv("SECURUS_DTMF_DELAY_SEC", "20.0"))
POST_DTMF_PAUSE_SEC = float(os.getenv("POST_DTMF_PAUSE_SEC", "5.0"))
GEMINI_VOICE = "Kore"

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
    url = f"{TOOL_SERVER_URL}{endpoint
