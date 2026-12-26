"""Passphrase PIN gate for incoming calls in telephone-assistant-tools.

Design:
- Unprompted right after Cora's initial greeting.
- 12-second total listening window with unlimited tries and a short cooldown.
- Voice activity gating (RMS energy + minimum duration) to ignore room tone.
- Transcript normalization and tolerant/fuzzy matching for "hi cora".
- Immediate unlock with Cora speaking "hey, what's up?" on match.
- Hang up if no match occurs before the 12-second deadline.
"""

from __future__ import annotations

import difflib
import re
import time
from dataclasses import dataclass
from typing import Callable, Optional


UNLOCK_RESPONSE = "hey, what's up?"
TARGET_PASSPHRASE = "hi cora"


@dataclass
class GateConfig:
    window_seconds: float = 12.0
    cooldown_seconds: float = 0.35
    min_speech_rms: float = 0.02
    min_speech_seconds: float = 0.25
    fuzzy_threshold: float = 0.72
    unlock_response: str = UNLOCK_RESPONSE


@dataclass
class GateResult:
    unlocked: bool
    reason: str
    transcript: str = ""
    response_text: Optional[str] = None


def normalize_transcript(text: str) -> str:
    """Normalize speech-to-text output for noisy telephony matching."""
    cleaned = text.lower().strip()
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


def is_passphrase_match(transcript: str, threshold: float = 0.72) -> bool:
    """Return True if transcript matches 'hi cora' under tolerant rules."""
    normalized = normalize_transcript(transcript)
    if not normalized:
        return False

    if normalized == TARGET_PASSPHRASE or f" {TARGET_PASSPHRASE} " in f" {normalized} ":
        return True

    tokens = normalized.split()
    for i in range(len(tokens)):
        for j in range(i + 1, min(len(tokens), i + 4) + 1):
            window = " ".join(tokens[i:j])
            ratio = difflib.SequenceMatcher(None, window, TARGET_PASSPHRASE).ratio()
            if ratio >= threshold:
                return True

    ratio = difflib.SequenceMatcher(None, normalized, TARGET_PASSPHRASE).ratio()
    return ratio >= threshold


def has_voice_activity(
    rms_energy: float,
    duration_seconds: float,
    config: GateConfig,
) -> bool:
    """Basic voice activity gate to skip silence and brief noise spikes."""
    return rms_energy >= config.min_speech_rms and duration_seconds >= config.min_speech_seconds


def run_passphrase_gate(
    listen_segment: Callable[[float], tuple[float, float, str]],
    speak: Callable[[str], None],
    hangup: Callable[[], None],
    config: Optional[GateConfig] = None,
) -> GateResult:
    """Run the 12-second unlimited-try passphrase gate after Cora's greeting.

    listen_segment(remaining_seconds) -> (rms_energy, duration_seconds, transcript)
    """
    cfg = config or GateConfig()
    deadline = time.monotonic() + cfg.window_seconds
    last_transcript = ""

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            hangup()
            return GateResult(
                unlocked=False,
                reason="timeout",
                transcript=last_transcript,
                response_text=None,
            )

        rms, duration, transcript = listen_segment(remaining)
        if transcript:
            last_transcript = transcript

        if has_voice_activity(rms, duration, cfg) and is_passphrase_match(
            transcript, threshold=cfg.fuzzy_threshold
        ):
            speak(cfg.unlock_response)
            return GateResult(
                unlocked=True,
                reason="matched",
                transcript=transcript,
                response_text=cfg.unlock_response,
            )

        time_left = deadline - time.monotonic()
        if time_left <= 0:
            hangup()
            return GateResult(
                unlocked=False,
                reason="timeout",
                transcript=last_transcript,
                response_text=None,
            )

        time.sleep(min(cfg.cooldown_seconds, time_left))
