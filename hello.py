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
- For email or texts, say they aren't hooked up yet.
- For ambiguous or uncommon town, street, or business names (such as Elizabethville, Salina, Millersburg, or Citywide), briefly repeat and confirm the spelling or state in one short phrase before reading final details.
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
    try:
        client = _get_http_client()
        resp = await asyncio.wait_for(
            client.post(url, json=payload, headers=headers),
            timeout=TOOL_TIMEOUT_SEC,
        )
        resp.raise_for_status()
        raw_text = resp.text
        data = await asyncio.to_thread(lambda: __import__("json").loads(raw_text) if raw_text else {})
        return await asyncio.to_thread(_format_tool_payload, data, MAX_TOOL_RESULT_CHARS)
    except (asyncio.TimeoutError, httpx.TimeoutException) as exc:
        logger.warning("Tool call to %s timed out: %s", path, exc)
        return "Couldn't pull that info right now."
    except httpx.HTTPStatusError as exc:
        status_code = exc.response.status_code if exc.response is not None else "unknown"
        logger.warning("Tool call to %s returned HTTP %s: %s", path, status_code, exc)
        return "Couldn't pull that info right now."
    except Exception as exc:
        logger.warning("Tool call to %s failed: %s", path, exc)
        return "Couldn't pull that info right now."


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
    async def read_emails(self, context: RunContext, max_results: int = 5) -> str:
        """Check email status."""
        return await _post_tool("/tools/read_emails", {"max_results": max_results})


    @function_tool
    async def read_email_full(self, context: RunContext, message_id: str) -> str:
        """Read the full body of a specific email."""
        return await _post_tool("/tools/read_email_full", {"message_id": message_id})

    @function_tool
    async def reply_to_email(
        self,
        context: RunContext,
        to: str,
        subject: str,
        body: str,
        thread_id: str = "",
        confirmed: bool = False,
    ) -> str:
        """Reply to an email only after explicit confirmation of subject, body, and sending."""
        if not confirmed:
            return "Please confirm the recipient, subject, and message body before I send the reply."
        return await _post_tool(
            "/tools/reply_email",
            {"to": to, "subject": subject, "body": body, "thread_id": thread_id or None, "confirmed": True},
        )

    @function_tool
    async def empty_trash(self, context: RunContext, confirmed: bool = False) -> str:
        """Empty the Trash folder only after explicit confirmation."""
        if not confirmed:
            return "Please confirm that you want me to permanently empty the trash."
        return await _post_tool("/tools/empty_trash", {"confirmed": True})

    @function_tool
    async def empty_spam(self, context: RunContext, confirmed: bool = False) -> str:
        """Empty the Spam folder only after explicit confirmation."""
        if not confirmed:
            return "Please confirm that you want me to permanently empty the spam folder."
        return await _post_tool("/tools/empty_spam", {"confirmed": True})

    @function_tool
    async def send_sms(self, context: RunContext, phone: str, message: str) -> str:
        """Check text messaging status."""
        return await _post_tool("/tools/send_sms", {"phone": phone, "message": message})


server = AgentServer()


def _find_sip_participant_identity(room: rtc.Room) -> Optional[str]:
    for participant in room.remote_participants.values():
        if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
            return participant.identity
    for participant in room.remote_participants.values():
        if participant.identity:
            return participant.identity
    return None


def _install_caller_audio_lock(room: rtc.Room, lock_state: dict) -> callable:
    """Suppress/mute incoming remote audio tracks while the 27-second lockout is active."""
    def _apply_track_lock(publication: rtc.RemoteTrackPublication) -> None:
        try:
            if publication.kind == rtc.TrackKind.KIND_AUDIO and hasattr(publication, "set_enabled"):
                publication.set_enabled(not lock_state["active"])
        except Exception as exc:
            logger.debug("Audio track lock toggle skipped: %s", exc)

    def _on_track_published(
        publication: rtc.RemoteTrackPublication,
        participant: rtc.RemoteParticipant,
    ) -> None:
        if lock_state["active"]:
            _apply_track_lock(publication)

    def _on_track_subscribed(
        track: rtc.Track,
        publication: rtc.RemoteTrackPublication,
        participant: rtc.RemoteParticipant,
    ) -> None:
        if lock_state["active"]:
            _apply_track_lock(publication)

    for participant in room.remote_participants.values():
        for pub in participant.track_publications.values():
            _apply_track_lock(pub)

    room.on("track_published", _on_track_published)
    room.on("track_subscribed", _on_track_subscribed)

    def _release() -> None:
        lock_state["active"] = False
        for participant in room.remote_participants.values():
            for pub in participant.track_publications.values():
                try:
                    if pub.kind == rtc.TrackKind.KIND_AUDIO and hasattr(pub, "set_enabled"):
                        pub.set_enabled(True)
                except Exception:
                    pass
        try:
            room.off("track_published", _on_track_published)
            room.off("track_subscribed", _on_track_subscribed)
        except Exception:
            pass

    return _release


async def _send_dtmf_once_unconditional(ctx: JobContext) -> bool:
    room = ctx.room
    lk_url = os.getenv("LIVEKIT_URL", "").strip()
    lk_key = os.getenv("LIVEKIT_API_KEY", "").strip()
    lk_secret = os.getenv("LIVEKIT_API_SECRET", "").strip()
    if not (lk_url and lk_key and lk_secret and room.name):
        logger.warning("Missing LiveKit credentials or room name; skipping DTMF send but keeping 27s lock.")
        return False

    target_identity = _find_sip_participant_identity(room)
    try:
        async with api.LiveKitAPI(lk_url, lk_key, lk_secret) as lkapi:
            sip_service = lkapi.sip
            if target_identity and hasattr(sip_service, "send_dtmf"):
                await sip_service.send_dtmf(
                    api.SendDTMFRequest(
                        room_name=room.name,
                        participant_identity=target_identity,
                        digits=DTMF_DIGIT,
                    )
                )
                logger.info("Sent DTMF digit '%s' once via sip.send_dtmf to '%s'.", DTMF_DIGIT, target_identity)
                return True
    except Exception as exc:
        logger.warning("sip.send_dtmf failed (continuing to fallback/lock): %s", exc)

    try:
        if hasattr(room, "local_participant") and hasattr(room.local_participant, "publish_dtmf"):
            await room.local_participant.publish_dtmf(code=1, digit=DTMF_DIGIT)
            logger.info("Sent DTMF digit '%s' once via local_participant.publish_dtmf.", DTMF_DIGIT)
            return True
    except Exception as exc:
        logger.warning("local_participant.publish_dtmf failed (continuing lock): %s", exc)

    return False


async def _run_locked_27s_sequence(ctx: JobContext) -> None:
    """Mandatory sequence: 20s caller audio block -> DTMF 1 -> 7s caller audio block."""
    lock_state = {"active": True}
    release_audio_lock = _install_caller_audio_lock(ctx.room, lock_state)
    try:
        logger.info("Starting mandatory %.1fs pre-DTMF caller audio lockout.", DTMF_DELAY_SEC)
        await asyncio.sleep(max(0.0, DTMF_DELAY_SEC))
        await _send_dtmf_once_unconditional(ctx)
        logger.info("Starting mandatory %.1fs post-DTMF caller audio lockout.", POST_DTMF_PAUSE_SEC)
        await asyncio.sleep(max(0.0, POST_DTMF_PAUSE_SEC))
    finally:
        release_audio_lock()
        logger.info("27-second caller audio lockout released; Cora greeting starting.")


@server.rtc_session(agent_name="voice-assistant")
async def entrypoint(ctx: JobContext) -> None:
    start_ts = time.monotonic()
    await ctx.connect()
    sequence_task = asyncio.create_task(_run_locked_27s_sequence(ctx))

    session = AgentSession(
        llm=google.realtime.RealtimeModel(voice="Kore"),
    )

    logged = False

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
        if not sequence_task.done():
            sequence_task.cancel()
            try:
                await sequence_task
            except BaseException:
                pass
        await _log_usage()

    ctx.add_shutdown_callback(_on_shutdown)

    # Hold session start until the unconditional 27s sequence finishes so Cora cannot speak early
    try:
        await sequence_task
    except asyncio.CancelledError:
        return

    await session.start(agent=CoraPhoneAgent(), room=ctx.room)
    await session.generate_reply(
        instructions="Greet the caller casually in one short sentence. Never say 'How may I help you today?' or 'How may I assist you today?'."
    )


if __name__ == "__main__":
    cli.run_app(server)
