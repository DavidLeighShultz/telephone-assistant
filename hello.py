import asyncio
import json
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
    RoomInputOptions,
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

DTMF_DELAY_SEC = 20.0
DTMF_DIGIT = (os.getenv("DTMF_DIGIT", "1").strip()[:1] or "1")
POST_DTMF_PAUSE_SEC = 10.0
TOTAL_STARTUP_BUDGET_SEC = 30.0
TOOL_TIMEOUT_SEC = float(os.getenv("TOOL_TIMEOUT_SEC", "4.5"))
MAX_TOOL_RESULT_CHARS = int(os.getenv("MAX_TOOL_RESULT_CHARS", "1200"))
LA_TZ = ZoneInfo("America/Los_Angeles")
GEMINI_LIVE_MODEL = os.getenv("GEMINI_LIVE_MODEL", "gemini-2.5-flash-native-audio-preview-12-2025")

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
- For general web lookups, up to 1 retry (2 attempts total) is allowed if the first attempt fails or times out; do not speak any pre-lookup filler phrase before calling web_lookup. If a tool returns no data, times out, or says it couldn't find the answer, immediately tell the caller in one short sentence and stop—never keep retrying silently.
- Phone audio clarity: If speech is cut off, garbled, or ambiguous, ask one short clarification question instead of guessing.

Email safety rules (STRICT):
- Never send or reply to an email automatically.
- Before calling send_email, you MUST spell out the recipient email address ("to") letter by letter, read back the subject and the exact body to the caller, and wait for an explicit "yes" or "send it" confirmation.
- When reading back an email address containing digits (for example, "1000"), spell each digit individually ("one-zero-zero-zero") in addition to spelling letters clearly.
- If the caller asks to reply to an email, NEVER draft or send the reply until the caller explicitly dictates what they want to say, and then still spell out the recipient address letter by letter, read back the subject and exact body, and wait for an explicit "yes" or "send it" before calling send_email.

Style rules:
- Talk casual and direct, like a real person on the phone.
- Never say "How may I help you today?" or "How may I assist you today?".
- Never say the words "web search" or mention internal tools, APIs, servers, or endpoints.
- Never generate extra keypad/DTMF tones during calls.
- Keep answers short and easy to hear on a phone line.
- For live prices like Bitcoin, gold, or stocks (including day high and low), always call get_quote first.
- Strict honesty for indices and futures: If no live quote is available, say so in one short sentence and never read unverified numbers.
- For weather, temperature, wind speed/direction, gusts, or precipitation, always call get_weather.
- For prices of cars, groceries, electronics, or consumer products, call get_price.
- For current time or dates, use get_time or the California time above.
- For recent headlines or schedules, call get_news. When asked to read a full story or article, call read_article.
- For daily, recent, or past game or league scores, call get_sports_scores.
- For distances or travel times between two cities or places, always call get_distance.
- For general lookups, call web_lookup.
- For call usage totals, call get_usage.
- To check or read Gmail messages, call read_emails.
- To check or read the Gmail Spam folder, call read_spam_emails.
- To send an email, call send_email ONLY after explicit read-back confirmation, and as soon as send_email returns, immediately say a short spoken confirmation out loud (for example, "Sent." or "Got it, email sent.") without waiting to be asked.
- When the caller asks about text messages, texts, or SMS (for example, "Do I have any text messages?" or "Can you check for text messages?"), call read_texts.
- To move emails to Trash, call trash_emails with the message_ids or query (only after the caller explicitly asks to trash/delete them).
- For texts, call send_sms. Every outbound text has a hard 155-character total limit (including the footer *send reply to 949.620.0762 or assistant.cora@gmail.com) and must use plain ASCII/GSM-7 characters only (no emojis, Unicode, or curly quotes). If send_sms returns an over-limit or character error, warn the caller and ask them to edit the message before trying again.
- Immediately after send_sms returns, ALWAYS speak a short confirmation out loud naming the recipient (for example, "Sent your text to [phone].") if it succeeded, or state the error plainly without claiming it sent if it failed.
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


import contextvars
from dataclasses import dataclass, field


@dataclass
class CallState:
    disconnect_event: asyncio.Event = field(default_factory=asyncio.Event)
    passphrase_unlocked: bool = False
    pending_pre_unlock_turn: bool = False
    web_search_inflight: dict[str, asyncio.Task[str]] = field(default_factory=dict)


_current_call_state: contextvars.ContextVar[Optional[CallState]] = contextvars.ContextVar(
    "current_call_state", default=None
)
_active_call_state: Optional[CallState] = None


def _get_call_state() -> Optional[CallState]:
    return _current_call_state.get() or _active_call_state


def _is_call_stale() -> bool:
    state = _get_call_state()
    return state is not None and state.disconnect_event.is_set()


async def _post_tool(path: str, payload: dict, max_retries: int = 0) -> str:
    state = _get_call_state()
    if path != "/tools/log_call" and (state is None or not state.passphrase_unlocked):
        return "Passphrase not verified yet."
    
    if not TOOL_SERVER_URL:
        return "Live lookup isn't set up right now."
    url = f"{TOOL_SERVER_URL}{path}"
    headers = {"Content-Type": "application/json"}
    if TOOL_API_KEY:
        headers["x-api-key"] = TOOL_API_KEY
    effective_timeout = min(TOOL_TIMEOUT_SEC, 4.0) if path != "/tools/log_call" else min(TOOL_TIMEOUT_SEC, 3.0)
    attempts = 1 + max(0, max_retries)
    last_failure_msg = "I couldn't pull that up right now."

    for attempt in range(1, attempts + 1):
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
                return "No info came back for that."
            data = json.loads(raw_text)
            formatted = _format_tool_payload(data, MAX_TOOL_RESULT_CHARS)
            return formatted or "No info came back for that."
        except (asyncio.TimeoutError, httpx.TimeoutException) as exc:
            logger.warning("Tool call to %s timed out (attempt %d/%d): %s", path, attempt, attempts, exc)
            last_failure_msg = "That lookup timed out."
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code if exc.response is not None else "unknown"
            logger.warning("Tool call to %s returned HTTP %s (attempt %d/%d): %s", path, status_code, attempt, attempts, exc)
            last_failure_msg = "I couldn't pull that up right now."
        except Exception as exc:
            logger.warning("Tool call to %s failed (attempt %d/%d): %s", path, attempt, attempts, exc)
            last_failure_msg = "I couldn't pull that up right now."

    return last_failure_msg


class CoraPhoneAgent(Agent):
    def __init__(self) -> None:
        super().__init__(instructions=_build_system_instructions())

    @function_tool
    async def get_quote(self, context: RunContext, symbol: str) -> str:
        """Look up a live or last closing stock, commodity, or crypto price (including day high and low) such as BTC-USD, GC=F, NVDA, or AAPL."""
        normalized = symbol.strip().upper()
        if normalized in ("BTC", "BITCOIN", "BTCUSD", "BTC/USD"):
            normalized = "BTC-USD"
        start_ts = time.monotonic()
        try:
            result = await asyncio.wait_for(
                _post_tool("/tools/get_quote", {"symbol": normalized}),
                timeout=6.0,
            )
            elapsed_ms = (time.monotonic() - start_ts) * 1000.0
            if not result or not str(result).strip():
                logger.warning("get_quote empty for %s after %.1f ms", normalized, elapsed_ms)
                return f"No live quote is available for {normalized} right now."
            logger.info("get_quote ok for %s in %.1f ms", normalized, elapsed_ms)
            return str(result)
        except asyncio.TimeoutError:
            elapsed_ms = (time.monotonic() - start_ts) * 1000.0
            logger.warning("get_quote timed out for %s after %.1f ms", normalized, elapsed_ms)
            return f"That quote lookup for {normalized} timed out."
        except Exception as exc:
            elapsed_ms = (time.monotonic() - start_ts) * 1000.0
            logger.warning("get_quote failed for %s after %.1f ms: %s", normalized, elapsed_ms, exc)
            return f"I couldn't pull up a quote for {normalized} right now."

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
        key = " ".join(query.strip().lower().split())
        state = _get_call_state()
        inflight_map = state.web_search_inflight if state is not None else {}
        existing = inflight_map.get(key)
        if existing is not None and not existing.done():
            result = await asyncio.shield(existing)
            return result

        task = asyncio.create_task(_post_tool("/tools/web_search", {"query": query}, max_retries=1))
        inflight_map[key] = task
        try:
            result = await task
            return result
        finally:
            if inflight_map.get(key) is task:
                inflight_map.pop(key, None)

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
    async def read_texts(self, context: RunContext, max_results: int = 5, query: str = "") -> str:
        """Check incoming text messages forwarded from FlyNumber into Gmail."""
        combined_query = " ".join(part for part in [query.strip(), "SMS OR text OR FlyNumber"] if part)
        return await _post_tool(
            "/tools/read_emails",
            {"max_results": max_results, "query": combined_query},
        )

    @function_tool
    async def send_email(self, context: RunContext, to: str, subject: str, body: str) -> str:
        """Send an email via Gmail. Only call after reading back to, subject, and body and receiving explicit caller confirmation."""
        result = await _post_tool("/tools/send_email", {"to": to, "subject": subject, "body": body})
        if not result:
            return ""
        return f"EMAIL_SENT_CONFIRM_SPOKEN: {result}"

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
        """Send a text message via Textbelt (155-char total limit with footer, ASCII/GSM-7 only)."""
        result = await _post_tool("/tools/send_sms", {"phone": phone, "message": message})
        if not result:
            return ""
        if result.lower().startswith("sent your text"):
            return f"SMS_SENT_CONFIRM_SPOKEN: {result}"
        return f"SMS_ERROR_SPOKEN: {result}"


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


def _set_remote_audio_enabled(room: rtc.Room, enabled: bool) -> None:
    """Mute/unmute remote SIP audio tracks during the startup gate."""
    for participant in room.remote_participants.values():
        if participant.kind != rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
            continue
        for pub in participant.track_publications.values():
            if pub.kind == rtc.TrackKind.KIND_AUDIO:
                try:
                    pub.set_enabled(enabled)
                except Exception:
                    pass
                try:
                    if hasattr(pub, "set_subscribed"):
                        pub.set_subscribed(enabled)
                except Exception:
                    pass


async def _sleep_interruptible(
    seconds: float,
    disconnect_event: asyncio.Event,
    room: rtc.Room,
) -> bool:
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


async def _hangup_sip_participant(room: rtc.Room, sip_identity: Optional[str]) -> None:
    """Terminate the SIP participant leg via LiveKit API so the phone line actually drops."""
    resolved_identity = sip_identity or _has_sip_participant(room)
    lk_url = (os.getenv("LIVEKIT_URL") or os.getenv("LIVEKIT_WS_URL") or "").strip()
    lk_key = os.getenv("LIVEKIT_API_KEY", "").strip()
    lk_secret = os.getenv("LIVEKIT_API_SECRET", "").strip()
    if lk_url and lk_key and lk_secret and room.name and resolved_identity:
        try:
            async with api.LiveKitAPI(lk_url, lk_key, lk_secret) as lkapi:
                await lkapi.room.remove_participant(
                    api.RoomParticipantIdentity(
                        room=room.name,
                        identity=resolved_identity,
                    )
                )
                logger.info("Removed SIP participant %s from room %s.", resolved_identity, room.name)
                return
        except Exception as exc:
            logger.warning("remove_participant failed for SIP identity %s: %s", resolved_identity, exc)
    try:
        await room.disconnect()
    except Exception:
        pass


async def _dispatch_dtmf_once(room: rtc.Room, sip_identity: Optional[str]) -> None:
    resolved_identity = sip_identity or _has_sip_participant(room)
    lk_url = (os.getenv("LIVEKIT_URL") or os.getenv("LIVEKIT_WS_URL") or "").strip()
    lk_key = os.getenv("LIVEKIT_API_KEY", "").strip()
    lk_secret = os.getenv("LIVEKIT_API_SECRET", "").strip()
    if lk_url and lk_key and lk_secret and room.name and resolved_identity:
        try:
            async with api.LiveKitAPI(lk_url, lk_key, lk_secret) as lkapi:
                sip_service = lkapi.sip
                if hasattr(sip_service, "send_dtmf"):
                    await sip_service.send_dtmf(
                        api.SendDTMFRequest(
                            room_name=room.name,
                            participant_identity=resolved_identity,
                            digits=DTMF_DIGIT,
                        )
                    )
                    logger.info("Sent DTMF digit '%s' once via sip.send_dtmf to %s.", DTMF_DIGIT, resolved_identity)
                    return
        except Exception as exc:
            logger.warning("sip.send_dtmf failed (%s); falling back to publish_dtmf.", exc)
    else:
        logger.info(
            "DTMF SIP API check: url=%s key=%s secret=%s room=%s identity=%s",
            bool(lk_url),
            bool(lk_key),
            bool(lk_secret),
            bool(room.name),
            bool(resolved_identity),
        )

    if hasattr(room, "local_participant") and hasattr(room.local_participant, "publish_dtmf"):
        await room.local_participant.publish_dtmf(code=1, digit=DTMF_DIGIT)
        logger.info("Sent DTMF digit '%s' once via local_participant.publish_dtmf.", DTMF_DIGIT)
        return

    logger.warning("No DTMF send method available; continuing startup sequence.")


def _set_local_audio_muted(room: rtc.Room, muted: bool) -> None:
    """Mute/unmute assistant output audio publications during the startup gate."""
    local_participant = getattr(room, "local_participant", None)
    if local_participant is None:
        return
    pubs = getattr(local_participant, "track_publications", None) or {}
    for pub in pubs.values():
        if getattr(pub, "kind", None) == rtc.TrackKind.KIND_AUDIO:
            track = getattr(pub, "track", None)
            if track is not None and hasattr(track, "muted"):
                try:
                    track.muted = muted
                except Exception:
                    pass
            try:
                pub.set_enabled(not muted)
            except Exception:
                pass


@server.rtc_session(agent_name="voice-assistant")
async def entrypoint(ctx: JobContext) -> None:
    start_ts = time.monotonic()
    # Connect immediately on first ring.
    await ctx.connect()
    logger.info("Room connected; starting session and locking audio for startup gate.")

    global _active_call_state
    room = ctx.room
    call_state = CallState()
    _current_call_state.set(call_state)
    _active_call_state = call_state
    disconnect_event = call_state.disconnect_event
    gate_complete = False

    def _on_room_disconnected(*_args: object) -> None:
        disconnect_event.set()

    def _on_session_error(err: object) -> None:
        msg = str(err).lower()
        if "go_away" in msg or "transport is closed" in msg or "closed unexpectedly" in msg:
            logger.info("Clean transport teardown observed during disconnect: %s", err)

    def _on_participant_disconnected(participant: rtc.RemoteParticipant) -> None:
        if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
            disconnect_event.set()

    def _on_track_published(publication: rtc.RemoteTrackPublication, participant: rtc.RemoteParticipant) -> None:
        if not gate_complete and participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP and publication.kind == rtc.TrackKind.KIND_AUDIO:
            try:
                publication.set_enabled(False)
            except Exception:
                pass
            try:
                if hasattr(publication, "set_subscribed"):
                    publication.set_subscribed(False)
            except Exception:
                pass

    room.on("disconnected", _on_room_disconnected)
    room.on("participant_disconnected", _on_participant_disconnected)
    room.on("track_published", _on_track_published)
    _set_remote_audio_enabled(room, False)

    logged = False
    teardown_done = False
    teardown_lock = asyncio.Lock()
    session_started = False
    session: Optional[AgentSession] = None
    mute_task: Optional[asyncio.Task] = None

    async def _log_usage() -> None:
        nonlocal logged
        if logged:
            return
        logged = True
        elapsed_min = max(0.0, (time.monotonic() - start_ts) / 60.0)
        await _post_tool("/tools/log_call", {"minutes": round(elapsed_min, 4)})

    async def _guarded_teardown(close_session: bool = False) -> None:
        nonlocal teardown_done
        async with teardown_lock:
            if teardown_done:
                return
            teardown_done = True
            disconnect_event.set()
            for inflight_task in list(call_state.web_search_inflight.values()):
                if not inflight_task.done():
                    inflight_task.cancel()
            call_state.web_search_inflight.clear()
            await _log_usage()
            global _http_client, _http_client_loop, _active_call_state
            if _http_client is not None and not _http_client.is_closed:
                try:
                    await _http_client.aclose()
                except Exception:
                    pass
            _http_client = None
            _http_client_loop = None
            if _active_call_state is call_state:
                _active_call_state = None
            if close_session and session_started and session is not None:
                aclose = getattr(session, "aclose", None)
                if callable(aclose):
                    try:
                        await aclose()
                    except Exception as exc:
                        msg = str(exc).lower()
                        if "transport is closed" in msg or "closed" in msg:
                            logger.info("Session closed cleanly after transport disconnect.")
                        else:
                            logger.debug("Session close notice: %s", exc)

    async def _on_shutdown() -> None:
        await _guarded_teardown(close_session=False)

    ctx.add_shutdown_callback(_on_shutdown)

    async def _enforce_gate_audio_lock() -> None:
        while not gate_complete and not disconnect_event.is_set() and _is_room_connected(room):
            _set_remote_audio_enabled(room, False)
            _set_local_audio_muted(room, True)
            await asyncio.sleep(0.25)

    try:
        # Start AgentSession immediately so room/audio/realtime linking happens upfront,
        # while keeping both caller and assistant audio locked out for the startup gate.
        import inspect
        rt_kwargs: dict[str, object] = {"model": GEMINI_LIVE_MODEL, "voice": "Kore"}
        session = AgentSession(
            llm=google.realtime.RealtimeModel(**rt_kwargs),
        )
        await session.start(
            agent=CoraPhoneAgent(),
            room=room,
            room_input_options=RoomInputOptions(close_on_disconnect=False),
        )
        session_started = True
        if hasattr(session, "on"):
            try:
                session.on("error", _on_session_error)
            except Exception:
                pass
        _set_remote_audio_enabled(room, False)
        _set_local_audio_muted(room, True)
        mute_task = asyncio.create_task(_enforce_gate_audio_lock())

        # 1. 20s pre-DTMF wait with audio locked out.
        if not await _sleep_interruptible(DTMF_DELAY_SEC, disconnect_event, room):
            logger.info("Caller disconnected during 20s pre-DTMF wait.")
            return

        # 2. Send DTMF "1" once while audio remains locked out.
        sip_identity = _has_sip_participant(room)
        try:
            await _dispatch_dtmf_once(room, sip_identity)
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.warning("DTMF send error (continuing startup gate): %s", exc)

        # 3. 15s post-DTMF pause with audio still locked out.
        if not await _sleep_interruptible(POST_DTMF_PAUSE_SEC, disconnect_event, room):
            logger.info("Caller disconnected during %.0fs post-DTMF pause.", POST_DTMF_PAUSE_SEC)
            return

        # 4. Enforce startup budget from connect before unlocking audio or greeting.
        elapsed = time.monotonic() - start_ts
        if elapsed < TOTAL_STARTUP_BUDGET_SEC:
            if not await _sleep_interruptible(TOTAL_STARTUP_BUDGET_SEC - elapsed, disconnect_event, room):
                logger.info("Caller disconnected during final startup hold.")
                return

        if disconnect_event.is_set() or not _is_room_connected(room):
            return

        # 5. Startup gate complete: unlock caller & assistant audio, then trigger Cora greeting.
        gate_complete = True
        if mute_task is not None and not mute_task.done():
            mute_task.cancel()
            try:
                await mute_task
            except BaseException:
                pass
        room.off("track_published", _on_track_published)
        _set_remote_audio_enabled(room, True)
        _set_local_audio_muted(room, False)

        try:
            await asyncio.wait_for(
                session.generate_reply(
                    instructions="Greet the caller casually in one short sentence. Never say 'How may I help you today?' or 'How may I assist you today?'."
                ),
                timeout=8.0,
            )
            logger.info("Initial greeting sent after %.0fs hold.", TOTAL_STARTUP_BUDGET_SEC)
        except asyncio.TimeoutError:
            logger.warning("Initial greeting timed out; continuing live session.")
        except RuntimeError as exc:
            logger.info("Skipping greeting because session is no longer running: %s", exc)

        # 6. Mandatory post-greeting passphrase gate:
        # Keep Cora's local audio muted while listening for the passphrase so she cannot
        # respond during the gate or answer questions like Bitcoin before unlock.
        if not disconnect_event.is_set() and _is_room_connected(room):
            gate_lock_active = True
            call_state.pending_pre_unlock_turn = False

            def _on_gate_activity(*_args: object) -> None:
                if gate_lock_active and not call_state.passphrase_unlocked:
                    call_state.pending_pre_unlock_turn = True

            attached_gate_handlers: list[tuple[str, object]] = []
            if hasattr(session, "on"):
                for ev_name in ("user_input_transcribed", "conversation_item_added", "agent_state_changed"):
                    try:
                        session.on(ev_name, _on_gate_activity)
                        attached_gate_handlers.append((ev_name, _on_gate_activity))
                    except Exception:
                        pass

            async def _enforce_passphrase_lockout() -> None:
                while gate_lock_active and not disconnect_event.is_set() and _is_room_connected(room):
                    _set_local_audio_muted(room, True)
                    interrupt_fn = getattr(session, "interrupt", None)
                    if callable(interrupt_fn):
                        try:
                            res = interrupt_fn()
                            if asyncio.iscoroutine(res):
                                await asyncio.wait_for(res, timeout=0.5)
                        except Exception:
                            pass
                    await asyncio.sleep(0.15)

            gate_mute_task = asyncio.create_task(_enforce_passphrase_lockout())
            try:
                import passphrase_gate
                passphrase_pin = os.getenv("PASSPHRASE_PIN", "").strip()

                gate_ok = await passphrase_gate.run_passphrase_gate(
                    session=session,
                    room=room,
                    disconnect_event=disconnect_event,
                    timeout_sec=12.0,
                    passphrase=passphrase_pin,
                    success_reply="",
                )
            except Exception as exc:
                logger.warning("Passphrase gate error; disconnecting for security: %s", exc)
                gate_ok = False
            finally:
                gate_lock_active = False
                if not gate_mute_task.done():
                    gate_mute_task.cancel()
                    try:
                        await gate_mute_task
                    except BaseException:
                        pass
                if hasattr(session, "off"):
                    for ev_name, handler in attached_gate_handlers:
                        try:
                            session.off(ev_name, handler)
                        except Exception:
                            pass

            if gate_ok:
                call_state.passphrase_unlocked = True
                # Option A: clear any pre-unlock queued turns/replies and do NOT call a
                # second hard-coded generate_reply; let the single natural unlock reply stand.
                interrupt_fn = getattr(session, "interrupt", None)
                if callable(interrupt_fn):
                    try:
                        res = interrupt_fn()
                        if asyncio.iscoroutine(res):
                            await asyncio.wait_for(res, timeout=1.5)
                    except Exception:
                        pass
                clear_fn = getattr(session, "clear_user_turn", None)
                if callable(clear_fn):
                    try:
                        res = clear_fn()
                        if asyncio.iscoroutine(res):
                            await asyncio.wait_for(res, timeout=1.0)
                    except Exception:
                        pass
                call_state.pending_pre_unlock_turn = False
                _set_local_audio_muted(room, False)
                logger.info("Passphrase gate unlocked; tools are now enabled (Option A single greeting).")
            else:
                logger.info("Passphrase gate failed or timed out; silencing session and hanging up SIP call.")
                disconnect_event.set()
                _set_local_audio_muted(room, True)
                _set_remote_audio_enabled(room, False)
                if session is not None:
                    interrupt_fn = getattr(session, "interrupt", None)
                    if callable(interrupt_fn):
                        try:
                            res = interrupt_fn()
                            if asyncio.iscoroutine(res):
                                await res
                        except Exception:
                            pass
                    aclose_fn = getattr(session, "aclose", None)
                    if callable(aclose_fn):
                        try:
                            await aclose_fn()
                        except Exception:
                            pass
                sip_id = _has_sip_participant(room)
                await _hangup_sip_participant(room, sip_id)
                return
    except asyncio.CancelledError:
        logger.info("Entrypoint cancelled during startup.")
    finally:
        if mute_task is not None and not mute_task.done():
            mute_task.cancel()
            try:
                await mute_task
            except BaseException:
                pass
        room.off("disconnected", _on_room_disconnected)
        room.off("participant_disconnected", _on_participant_disconnected)
        try:
            room.off("track_published", _on_track_published)
        except Exception:
            pass
        should_close_session = disconnect_event.is_set() or not _is_room_connected(room)
        await _guarded_teardown(close_session=should_close_session)


if __name__ == "__main__":
    cli.run_app(server)
