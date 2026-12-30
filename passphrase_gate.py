"""Async passphrase PIN gate for incoming calls in telephone-assistant.

Design:
- Triggered right after Cora's initial greeting.
- 12-second total listening window with unlimited tries.
- Reads PASSPHRASE_PIN from environment (or explicit argument) and normalizes
  both the expected passphrase and caller transcripts for tolerant telephony matching.
- Listens to AgentSession user-transcript / speech events and/or LiveKit room
  transcription events without blocking the asyncio event loop.
- Speaks success_reply ("hey, what's up?") on match and returns True.
- Returns False on timeout or disconnect so entrypoint can perform a clean SIP hang-up.
"""

from __future__ import annotations

import asyncio
import difflib
import logging
import os
import re
import time
from typing import Any, Optional

logger = logging.getLogger("voice-assistant-agent.passphrase-gate")

DEFAULT_UNLOCK_RESPONSE = "hey, what's up?"
DEFAULT_TARGET_PASSPHRASE = "hi cora"


def normalize_text(text: str) -> str:
    """Normalize speech-to-text output and passphrases for telephony matching."""
    cleaned = (text or "").lower().strip()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    replacements = {
        "hey": "hi",
        "hie": "hi",
        "high": "hi",
        "kora": "cora",
        "korah": "cora",
        "coral": "cora",
        "aura": "cora",
        "nora": "cora",
        "laura": "cora",
    }
    tokens = [replacements.get(tok, tok) for tok in cleaned.split() if tok]
    return " ".join(tokens)


def is_passphrase_match(
    transcript: str,
    expected_passphrase: str,
    threshold: float = 0.72,
) -> bool:
    """Return True if transcript matches expected_passphrase under tolerant rules."""
    target = normalize_text(expected_passphrase)
    if not target:
        # Fail closed if PASSPHRASE_PIN is missing or blank.
        return False

    normalized = normalize_text(transcript)
    if not normalized:
        return False

    if normalized == target or f" {target} " in f" {normalized} ":
        return True

    target_len = max(1, len(target.split()))
    tokens = normalized.split()
    for i in range(len(tokens)):
        for j in range(i + 1, min(len(tokens), i + target_len + 2) + 1):
            window = " ".join(tokens[i:j])
            ratio = difflib.SequenceMatcher(None, window, target).ratio()
            if ratio >= threshold:
                return True

    ratio = difflib.SequenceMatcher(None, normalized, target).ratio()
    return ratio >= threshold


def _extract_transcript_text(event: Any) -> str:
    """Extract text from LiveKit Agents session events or room transcription args."""
    if isinstance(event, str):
        return event.strip()
    if event is None:
        return ""
    for attr in ("transcript", "text", "content"):
        val = getattr(event, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    item = getattr(event, "item", None)
    if item is not None:
        content = getattr(item, "content", None)
        if isinstance(content, list):
            parts = [str(p).strip() for p in content if isinstance(p, str) and p.strip()]
            if parts:
                return " ".join(parts)
        elif isinstance(content, str) and content.strip():
            return content.strip()
    if isinstance(event, dict):
        for key in ("transcript", "text", "content"):
            val = event.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return ""


async def run_passphrase_gate(
    session: Any,
    room: Any,
    disconnect_event: Optional[asyncio.Event] = None,
    timeout_sec: float = 12.0,
    passphrase: Optional[str] = None,
    success_reply: str = DEFAULT_UNLOCK_RESPONSE,
    fuzzy_threshold: float = 0.72,
) -> bool:
    """Await a matching caller passphrase within timeout_sec (unlimited retries).

    Returns True on match (after speaking success_reply), or False on timeout,
    missing secret, error, or disconnect.
    """
    expected = (passphrase if passphrase is not None else os.getenv("PASSPHRASE_PIN", "")).strip()
    if not expected:
        logger.warning("PASSPHRASE_PIN is empty or unset; failing closed.")
        return False

    transcript_queue: asyncio.Queue[str] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def _enqueue_transcript(text: str) -> None:
        cleaned = (text or "").strip()
        if not cleaned:
            return
        try:
            if loop.is_closed():
                return
            loop.call_soon_threadsafe(transcript_queue.put_nowait, cleaned)
        except Exception:
            pass

    def _on_user_input_transcribed(event: Any) -> None:
        # Accept final transcripts (and interim if final flag is absent).
        is_final = getattr(event, "is_final", None)
        if is_final is False:
            return
        text = _extract_transcript_text(event)
        if text:
            _enqueue_transcript(text)

    def _on_conversation_item_added(event: Any) -> None:
        item = getattr(event, "item", None)
        role = getattr(item, "role", None) or (event.get("role") if isinstance(event, dict) else None)
        if role and str(role).lower() not in ("user", "caller"):
            return
        text = _extract_transcript_text(event)
        if text:
            _enqueue_transcript(text)

    def _on_transcription_received(segments: Any, participant: Any = None, *_args: Any) -> None:
        # Ignore transcripts from the local agent itself.
        local_p = getattr(room, "local_participant", None)
        if participant is not None and local_p is not None and participant == local_p:
            return
        if isinstance(segments, (list, tuple)):
            parts = []
            for seg in segments:
                if getattr(seg, "final", True) is False:
                    continue
                txt = getattr(seg, "text", None) or (seg.get("text") if isinstance(seg, dict) else "")
                if txt:
                    parts.append(str(txt).strip())
            if parts:
                _enqueue_transcript(" ".join(parts))

    attached_session_handlers: list[tuple[str, Any]] = []
    if session is not None and hasattr(session, "on"):
        for event_name, handler in (
            ("user_input_transcribed", _on_user_input_transcribed),
            ("conversation_item_added", _on_conversation_item_added),
        ):
            try:
                session.on(event_name, handler)
                attached_session_handlers.append((event_name, handler))
            except Exception:
                pass

    room_handler_attached = False
    if room is not None and hasattr(room, "on"):
        try:
            room.on("transcription_received", _on_transcription_received)
            room_handler_attached = True
        except Exception:
            pass

    deadline = time.monotonic() + max(0.5, float(timeout_sec))
    matched = False
    last_norm_transcript = ""
    last_transcript_ts = 0.0

    try:
        while True:
            if disconnect_event is not None and disconnect_event.is_set():
                return False

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.info("Passphrase gate timed out after %.1fs.", timeout_sec)
                return False

            try:
                transcript = await asyncio.wait_for(transcript_queue.get(), timeout=remaining)
            except asyncio.TimeoutError:
                logger.info("Passphrase gate timed out waiting for transcript.")
                return False

            now_ts = time.monotonic()
            norm_t = normalize_text(transcript)
            if norm_t and norm_t == last_norm_transcript and (now_ts - last_transcript_ts) < 1.5:
                continue
            last_norm_transcript = norm_t
            last_transcript_ts = now_ts

            logger.info("Passphrase gate heard transcript: %r", transcript)
            if is_passphrase_match(transcript, expected, threshold=fuzzy_threshold):
                matched = True
                break
            # Unlimited retries within the remaining 12s window.
    finally:
        if session is not None and hasattr(session, "off"):
            for event_name, handler in attached_session_handlers:
                try:
                    session.off(event_name, handler)
                except Exception:
                    pass
        if room_handler_attached and room is not None and hasattr(room, "off"):
            try:
                room.off("transcription_received", _on_transcription_received)
            except Exception:
                pass

    if not matched:
        return False

    # Interrupt any in-flight/queued model turn from the passphrase utterance before speaking once.
    interrupt_fn = getattr(session, "interrupt", None)
    if callable(interrupt_fn):
        try:
            res = interrupt_fn()
            if asyncio.iscoroutine(res):
                await asyncio.wait_for(res, timeout=1.5)
        except Exception as exc:
            logger.debug("Pre-unlock interrupt skipped: %s", exc)

    spoken = False
    if success_reply and success_reply.strip():
        try:
            await asyncio.wait_for(
                session.generate_reply(
                    instructions=(
                        f"Say exactly: {success_reply}. "
                        "Do not add any follow-up question or second sentence."
                    )
                ),
                timeout=6.0,
            )
            spoken = True
        except Exception as exc:
            logger.warning("Failed to speak passphrase unlock reply: %s", exc)

    # Drain any duplicate queued turn triggered right after the unlock utterance.
    await asyncio.sleep(0.35)
    if spoken and callable(interrupt_fn):
        try:
            res = interrupt_fn()
            if asyncio.iscoroutine(res):
                await asyncio.wait_for(res, timeout=1.0)
        except Exception:
            pass

    return True
