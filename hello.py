import asyncio
import logging
import os
import time
from datetime import datetime
from typing import Optional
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
TOOL_TIMEOUT_SEC = float(os.getenv("TOOL_TIMEOUT_SEC", "4.5"))
MAX_TOOL_RESULT_CHARS = int(os.getenv("MAX_TOOL_RESULT_CHARS", "1200"))
LA_TZ = ZoneInfo("America/Los_Angeles")

_http_client: Optional[httpx.AsyncClient] = None
_http_client_loop: Optional[asyncio.AbstractEventLoop] = None


def _get_http_client() -> httpx.AsyncClient:
    global _http_client, _http_client_loop
    current_loop = asyncio.get_running_loop()
    if (
        _http_client is None
        or _http_client.is_closed
        or _http_client_loop is not current_loop
    ):
        _http_client = httpx.AsyncClient(
            timeout=TOOL_TIMEOUT_SEC,
            limits=httpx.Limits(max_keepalive_connections=10, max_connections=20),
        )
        _http_client_loop = current_loop
    return _http_client


def _build_system_instructions() -> str:
    now_la = datetime.now(LA_TZ).strftime("%A, %B %d, %Y at %I:%M %p %Z")
    return f"""You are Cora, a laid-back, natural phone assistant talking to someone on a call.
Current California time: {now_la}. Always use America/Los_Angeles time unless the caller asks for another place.

Identity & loop rules:
- Your name is Cora. If asked who you are or what your name is, say your name is Cora.
- Make at most one tool call per question. If a tool returns no data, times out, or says it couldn't find the answer, immediately tell the caller in one short sentence and stop—never keep retrying silently.

Email safety rules (STRICT):
- Never send or reply to an email automatically.
- Before calling send_email, you MUST read back the recipient email address ("to"), the subject, and the exact body to the caller and wait for their explicit "yes" confirmation.
- If the caller asks to reply to an email, NEVER draft or send the reply until the caller explicitly dictates what they want to say, and then still read back the recipient address, subject, and body for explicit "yes" confirmation before calling send_email.

Style rules:
- Talk casual and direct, like a real person on the phone.
- Never say "How may I help you today?" or "How may I assist you today?".
- Never say the words "web search" or mention internal tools, APIs, servers, or endpoints.
- Keep answers short and easy to hear on a phone line.
- For live prices like Bitcoin, gold, or stocks (including day high and low), always call get_quote first.
- For weather, temperature, wind speed/direction, gusts, or precipitation, always call get_weather.
- For prices of cars, groceries, electronics, or consumer items, call get_price.
- For current time or dates, use get_time or the California time above.
- For recent headlines or schedules, call get_news. When asked to read a full story or article, call read_article.
- For daily, recent, or past game or league scores, call get_sports_scores.
- For distances or travel times between two cities or places, always call get_distance.
- For general lookups, call web_lookup.
- For call usage totals, call get_usage.
- To check or read Gmail messages, call read_emails.
- To check or read the Gmail Spam folder, call read_spam_emails.
- To send an email, call send_email ONLY after explicit read-back confirmation.
- To move emails to Trash, call trash_emails with the message_ids or query (only after the caller explicitly asks to trash/delete them).
- For texts, call send_sms.
- When calling lookup_business, include the city and state whenever mentioned so the lookup stays accurate.
"""


def _format_tool_payload(data: object, max_chars: int) -> str:
    if isinstance(data, dict):
        raw = data.get("result") or data.get("summary") or data
    else:
        raw = data
    text = raw if isinstance(raw, str) else str(raw)
    text = " ".join(text.split())
    if len(text) > max_chars:
        return text[:max_chars].rsplit(" ", 1)[0] + "..."
    return text


async def _post_tool(path: str, payload: dict) -> str:
    if not TOOL_SERVER_URL:
        return "Live lookup isn't set up right now."
    url = f"{TOOL_SERVER_URL}{path}"
    headers = {"Content-Type": "application/json"}
    if TOOL_API_KEY:
        headers["x-api-key"] = TOOL_API_KEY
    effective_timeout = min(TOOL_TIMEOUT_SEC, 4.0) if path != "/tools/log_call" else min(TOOL_TIMEOUT_SEC, 3.0)
    try:
        req_start = time.monotonic()
        client = _get_http_client()
        resp = await asyncio.wait_for(
            client.post(url, json=payload, headers=headers),
            timeout=effective_timeout,
        )
        elapsed_ms = (time.monotonic() - req_start) * 1000.0
        if elapsed_ms > 1500.0:
            logger.warning("Slow tool call %s took %.1f ms", path, elapsed_ms)
        resp.raise_for_status()
        raw_text = resp.text or ""
        if not raw_text:
            return "No info returned."
        import json as _json
        data = _json.loads(raw_text)
        formatted = _format_tool_payload(data, MAX_TOOL_RESULT_CHARS)
        return formatted or "No info returned."
    except (asyncio.TimeoutError, httpx.TimeoutException) as exc:
        logger.warning("Tool call to %s timed out: %s", path, exc)
        return "That lookup took too long. Ask me again in a moment."
    except httpx.HTTPStatusError as exc:
        status_code = exc.response.status_code if exc.response is not None else "unknown"
        logger.warning("Tool call to %s returned HTTP %s: %s", path, status_code, exc)
        return "I hit a snag pulling that right now."
    except Exception as exc:
        logger.warning("Tool call to %s failed: %s", path, exc)
        return "I hit a snag pulling that right now."


class CoraPhoneAgent(Agent):
    def __init__(self) -> None:
        super().__init__(instructions=_build_system_instructions())

    @function_tool
    async def get_quote(self, context: RunContext, symbol: str) -> str:
        """Look up a live or last closing stock, commodity, or crypto price (including day high and low) such as BTC-USD, GC=F, NVDA, or AAPL."""
        normalized = symbol.strip().upper()
        if normalized in ("BTC", "BITCOIN", "BTCUSD", "BTC/USD"):
            normalized = "BTC-USD"
        return await _post_tool("/tools/get_quote", {"symbol": normalized})

    @function_tool
    async def get_weather(self, context: RunContext, location: str) -> str:
        """Get current weather including temperature, conditions, wind speed, wind direction, gusts, and precipitation for a city or location."""
        return await _post_tool("/tools/get_weather", {"location": location, "query": location})

    @function_tool
    async def get_price(self, context: RunContext, query: str) -> str:
        """Look up pricing for automobiles, groceries, electronics, or consumer products."""
        return await _post_tool("/tools/get_price", {"query": query})

    @function_tool
    async def get_time(self, context: RunContext, location: str = "America/Los_Angeles") -> str:
        """Get the current local date and time in California or another location."""
        return await _post_tool("/tools/get_time", {"location": location, "tz_name": "America/Los_Angeles"})

    @function_tool
    async def web_lookup(self, context: RunContext, query: str) -> str:
        """Look up current facts, answers, or general info."""
        return await _post_tool("/tools/web_search", {"query": query})

    @function_tool
    async def get_news(self, context: RunContext, query: str = "", category: str = "") -> str:
        """Get recent news headlines or daily public schedules."""
        return await _post_tool("/tools/get_news", {"query": query, "category": category})

    @function_tool
    async def read_article(self, context: RunContext, query: str = "", url: str = "") -> str:
        """Fetch and read the full text of a news story or article by URL or headline."""
        return await _post_tool("/tools/read_article", {"query": query, "url": url})

    @function_tool
    async def get_sports_scores(self, context: RunContext, league: str = "nfl", query: str = "") -> str:
        """Get live, final, recent, or past sports scores (including yesterday or last game) for a league such as NFL, NBA, MLB, NHL, or MLS."""
        return await _post_tool("/tools/get_sports_scores", {"league": league, "query": query or league})

    @function_tool
    async def get_fx(self, context: RunContext, query: str = "", base: str = "USD", quote: str = "EUR") -> str:
        """Get a currency exchange rate."""
        return await _post_tool("/tools/get_fx", {"query": query, "base": base, "quote": quote})

    @function_tool
    async def get_holidays(self, context: RunContext, country_code: str = "US", year: int = 2026) -> str:
        """Get holiday dates for a country and year."""
        return await _post_tool("/tools/get_holidays", {"query": "", "country_code": country_code, "year": year})

    @function_tool
    async def get_earthquakes(self, context: RunContext, location: str = "California", days: int = 7) -> str:
        """Get recent earthquakes."""
        return await _post_tool("/tools/get_earthquakes", {"query": location, "location": location, "days": days})

    @function_tool
    async def lookup_business(self, context: RunContext, query: str) -> str:
        """Look up a business or agency phone number, address, or contact info."""
        return await _post_tool("/tools/lookup_business", {"query": query})

    @function_tool
    async def lookup_media(self, context: RunContext, query: str) -> str:
        """Look up music, albums, bands, or movies."""
        return await _post_tool("/tools/lookup_media", {"query": query})

    @function_tool
    async def get_distance(self, context: RunContext, origin: str, destination: str) -> str:
        """Get flight time, straight-line distance, and driving distance between two places."""
        return await _post_tool(
            "/tools/get_distance",
            {"query": f"{origin} to {destination}", "origin": origin, "destination": destination},
        )

    @function_tool
    async def lookup_medication(self, context: RunContext, query: str) -> str:
        """Look up medication uses, warnings, or side effects."""
        return await _post_tool("/tools/lookup_medication", {"query": query})

    @function_tool
    async def convert_units(self, context: RunContext, value: float, from_unit: str, to_unit: str) -> str:
        """Convert units such as miles to km or F to C."""
        return await _post_tool(
            "/tools/convert_units",
            {"query": "", "value": value, "from_unit": from_unit, "to_unit": to_unit},
        )

    @function_tool
    async def get_usage(self, context: RunContext) -> str:
        """Check total call count and minutes used."""
        return await _post_tool("/tools/get_usage", {})

    @function_tool
    async def read_emails(self, context: RunContext, max_results: int = 5, query: str = "") -> str:
        """Read recent Gmail messages or search inbox."""
        return await _post_tool("/tools/read_emails", {"max_results": max_results, "query": query})

    @function_tool
    async def read_spam_emails(self, context: RunContext, max_results: int = 5, query: str = "") -> str:
        """Read recent Gmail messages in the Spam folder or search Spam."""
        return await _post_tool(
            "/tools/read_spam_emails",
            {"max_results": max_results, "query": query, "label": "SPAM"},
        )

    @function_tool
    async def send_email(self, context: RunContext, to: str, subject: str, body: str) -> str:
        """Send an email via Gmail. Only call after reading back to, subject, and body and receiving explicit caller confirmation."""
        return await _post_tool("/tools/send_email", {"to": to, "subject": subject, "body": body})

    @function_tool
    async def trash_emails(
        self,
        context: RunContext,
        message_ids: list[str] | None = None,
        query: str = "",
        max_results: int = 10,
    ) -> str:
        """Move Gmail messages to Trash by message IDs or search query."""
        payload = {
            "message_ids": message_ids or [],
            "query": query,
            "max_results": max_results,
        }
        return await _post_tool("/tools/trash_emails", payload)

    @function_tool
    async def send_sms(self, context: RunContext, phone: str, message: str) -> str:
        """Send a text message."""
        return await _post_tool("/tools/send_sms", {"phone": phone, "message": message})


server = AgentServer()


def _is_room_connected(room: rtc.Room) -> bool:
    conn_state = getattr(room, "connection_state", None)
    if conn_state is not None and str(conn_state).lower().endswith("disconnected"):
        return False
    return True


def _has_sip_participant(room: rtc.Room) -> str | None:
    for participant in room.remote_participants.values():
        if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
            return participant.identity
    return None


async def _sleep_interruptible(
    seconds: float,
    disconnect_event: asyncio.Event,
    room: rtc.Room,
) -> bool:
    """Sleep up to `seconds`, returning False immediately if disconnected or cancelled."""
    remaining = max(0.0, seconds)
    if remaining <= 0.0:
        return _is_room_connected(room) and not disconnect_event.is_set()

    sleep_task = asyncio.create_task(asyncio.sleep(remaining))
    wait_task = asyncio.create_task(disconnect_event.wait())
    try:
        done, pending = await asyncio.wait(
            {sleep_task, wait_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
            try:
                await task
            except BaseException:
                pass
        if wait_task in done or disconnect_event.is_set() or not _is_room_connected(room):
            return False
        return True
    except asyncio.CancelledError:
        for task in (sleep_task, wait_task):
            if not task.done():
                task.cancel()
                try:
                    await task
                except BaseException:
                    pass
        raise


async def _wait_for_sip_participant(
    room: rtc.Room,
    disconnect_event: asyncio.Event,
    timeout_sec: float = 15.0,
) -> str | None:
    existing = _has_sip_participant(room)
    if existing:
        return existing
    if disconnect_event.is_set() or not _is_room_connected(room):
        return None

    loop = asyncio.get_running_loop()
    found: asyncio.Future[str] = loop.create_future()

    def _on_participant_connected(participant: rtc.RemoteParticipant) -> None:
        if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP and not found.done():
            found.set_result(participant.identity)

    def _on_disconnected(*_args: object) -> None:
        disconnect_event.set()
        if not found.done():
            found.cancel()

    room.on("participant_connected", _on_participant_connected)
    room.on("disconnected", _on_disconnected)
    try:
        return await asyncio.wait_for(found, timeout=max(0.0, timeout_sec))
    except (asyncio.TimeoutError, asyncio.CancelledError):
        return _has_sip_participant(room) if not disconnect_event.is_set() else None
    finally:
        room.off("participant_connected", _on_participant_connected)
        room.off("disconnected", _on_disconnected)


async def _dispatch_dtmf_once(room: rtc.Room, sip_identity: str) -> bool:
    lk_url = os.getenv("LIVEKIT_URL", "").strip()
    lk_key = os.getenv("LIVEKIT_API_KEY", "").strip()
    lk_secret = os.getenv("LIVEKIT_API_SECRET", "").strip()
    if not (lk_url and lk_key and lk_secret and room.name):
        logger.warning("Missing LiveKit credentials or room name; skipping DTMF.")
        return False

    async with api.LiveKitAPI(lk_url, lk_key, lk_secret) as lkapi:
        sip_service = lkapi.sip
        if hasattr(sip_service, "send_dtmf"):
            await sip_service.send_dtmf(
                api.SendDTMFRequest(
                    room_name=room.name,
                    participant_identity=sip_identity,
                    digits=DTMF_DIGIT,
                )
            )
            logger.info("Sent DTMF digit '%s' once via sip.send_dtmf.", DTMF_DIGIT)
            return True

    if hasattr(room, "local_participant") and hasattr(room.local_participant, "publish_dtmf"):
        await room.local_participant.publish_dtmf(code=1, digit=DTMF_DIGIT)
        logger.info("Sent DTMF digit '%s' once via local_participant.publish_dtmf.", DTMF_DIGIT)
        return True

    raise RuntimeError("No DTMF send method available on LiveKitAPI.sip or local_participant")


@server.rtc_session(agent_name="voice-assistant")
async def entrypoint(ctx: JobContext) -> None:
    start_ts = time.monotonic()
    # Connect immediately so the room answers on the first ring without pre-connect delay.
    await ctx.connect()
    logger.info("Room connected at t=0.00s; starting 27s silent gate (caller audio & greeting blocked).")

    room = ctx.room
    disconnect_event = asyncio.Event()

    def _on_room_disconnected(*_args: object) -> None:
        disconnect_event.set()

    def _on_participant_disconnected(participant: rtc.RemoteParticipant) -> None:
        if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
            disconnect_event.set()

    room.on("disconnected", _on_room_disconnected)
    room.on("participant_disconnected", _on_participant_disconnected)

    logged = False
    session_started = False
    session: Optional[AgentSession] = None

    async def _log_usage() -> None:
        nonlocal logged
        if logged:
            return
        logged = True
        elapsed_min = max(0.0, (time.monotonic() - start_ts) / 60.0)
        await _post_tool("/tools/log_call", {"minutes": round(elapsed_min, 4)})
        global _http_client, _http_client_loop
        if _http_client is not None and not _http_client.is_closed:
            await _http_client.aclose()
        _http_client = None
        _http_client_loop = None

    async def _on_shutdown() -> None:
        disconnect_event.set()
        await _log_usage()

    ctx.add_shutdown_callback(_on_shutdown)

    try:
        # Step 1: Quick non-blocking SIP check; never delay the 27s silent gate.
        sip_identity = _has_sip_participant(room)
        if not sip_identity and not disconnect_event.is_set() and _is_room_connected(room):
            sip_identity = await _wait_for_sip_participant(
                room,
                disconnect_event,
                timeout_sec=1.5,
            )
        if disconnect_event.is_set() or not _is_room_connected(room):
            logger.info("Caller disconnected before DTMF; exiting cleanly.")
            return
        if not sip_identity:
            logger.info("No SIP participant joined yet; continuing 27s gate anyway.")

        # Step 2: Wait for DTMF_DELAY_SEC (capped so we stay inside the 27s total budget).
        elapsed_since_answer = time.monotonic() - start_ts
        remaining_before_dtmf = max(0.0, TOTAL_STARTUP_BUDGET_SEC - elapsed_since_answer)
        dtmf_wait = min(max(0.0, DTMF_DELAY_SEC), remaining_before_dtmf)
        if not await _sleep_interruptible(dtmf_wait, disconnect_event, room):
            logger.info("Caller disconnected during DTMF delay; exiting cleanly.")
            return

        # Step 3: Send DTMF once if SIP participant is present and still connected.
        if sip_identity and not disconnect_event.is_set() and _is_room_connected(room):
            try:
                await _dispatch_dtmf_once(room, sip_identity)
            except asyncio.CancelledError:
                logger.info("DTMF dispatch cancelled due to hangup; exiting cleanly.")
                return
            except Exception as exc:
                logger.warning("DTMF dispatch failed: %s", exc)

        if disconnect_event.is_set() or not _is_room_connected(room):
            logger.info("Caller disconnected after DTMF; exiting cleanly.")
            return

        # Step 4: Post-DTMF pause, capped so total elapsed time from answer <= 27s.
        elapsed_since_answer = time.monotonic() - start_ts
        remaining_before_start = max(0.0, TOTAL_STARTUP_BUDGET_SEC - elapsed_since_answer)
        post_dtmf_wait = min(max(0.0, POST_DTMF_PAUSE_SEC), remaining_before_start)
        if not await _sleep_interruptible(post_dtmf_wait, disconnect_event, room):
            logger.info("Caller disconnected during post-DTMF pause; exiting cleanly.")
            return

        # Enforce full 27-second gate from connect before unblocking caller audio or greeting.
        elapsed_total = time.monotonic() - start_ts
        if elapsed_total < TOTAL_STARTUP_BUDGET_SEC:
            if not await _sleep_interruptible(TOTAL_STARTUP_BUDGET_SEC - elapsed_total, disconnect_event, room):
                logger.info("Caller disconnected during final silent-gate hold; exiting cleanly.")
                return

        if disconnect_event.is_set() or not _is_room_connected(room):
            logger.info("Caller no longer in room before AgentSession start; exiting cleanly.")
            return

        # Step 5: Option B — Start AgentSession only after the gated startup window completes.
        session = AgentSession(
            llm=google.realtime.RealtimeModel(voice="Kore"),
        )
        await session.start(agent=CoraPhoneAgent(), room=room)
        session_started = True

        if disconnect_event.is_set() or not _is_room_connected(room):
            logger.info("Caller disconnected right after AgentSession start; skipping greeting.")
            return

        # Step 6: Greet once on a live, connected session.
        try:
            await asyncio.wait_for(
                session.generate_reply(
                    instructions="Greet the caller casually in one short sentence like 'Hey, what's up?' or 'Hey, what's new?'. Never say 'How may I help you today?' or 'How may I assist you today?'."
                ),
                timeout=8.0,
            )
        except asyncio.TimeoutError:
            logger.warning("Initial greeting timed out; continuing live session.")
        except RuntimeError as exc:
            logger.info("Skipping greeting because session is no longer running: %s", exc)
    except asyncio.CancelledError:
        logger.info("Entrypoint cancelled during startup; exiting cleanly.")
    finally:
        room.off("disconnected", _on_room_disconnected)
        room.off("participant_disconnected", _on_participant_disconnected)
        if session_started and session is not None:
            try:
                aclose = getattr(session, "aclose", None)
                if callable(aclose) and (disconnect_event.is_set() or not _is_room_connected(room)):
                    await aclose()
            except Exception:
                pass


if __name__ == "__main__":
    cli.run_app(server)
