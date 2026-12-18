#!/usr/bin/env python3
"""Record one MIRA request and extract a granular item and container fill level.

Default pipeline:
    microphone -> WAV -> OpenAI transcription -> structured extraction -> JSON

Development options:
    --text "幫我拿八分滿的紅豆"
    --audio command.wav
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
import wave
from collections import deque
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import sounddevice as sd
import numpy as np
from openai import OpenAI


TRANSCRIPTION_MODEL = "gpt-4o-mini-transcribe"
PARSER_MODEL = "gpt-4o-mini"
SAMPLE_RATE_HZ = 48000

DEFAULT_CHUNK_SEC = 0.05
DEFAULT_SILENCE_SECONDS = 1.5
DEFAULT_MIN_SPEECH_SECONDS = 0.3
DEFAULT_PRE_SPEECH_SECONDS = 0.4
DEFAULT_MAX_SPEECH_SECONDS = 15.0
DEFAULT_MAX_LISTEN_SECONDS = 0.0
DEFAULT_AMBIENT_CALIBRATION_SECONDS = 0.4
DEFAULT_MIN_AUTO_THRESHOLD = 0.015
DEFAULT_NOISE_MULTIPLIER = 2.5
DEFAULT_START_CONSECUTIVE_CHUNKS = 2
DEFAULT_TAIL_KEEP_SECONDS = 0.3
DEFAULT_LIVE_TRANSCRIPT_INTERVAL = 1.2


class EmptyTranscriptError(RuntimeError):
    """Raised when transcription succeeds but returns empty text."""

ITEM_CLARIFICATION_ZH = (
    "請提供固體顆粒狀的物品，例如紅豆、綠豆、玉米粒或小糖果。"
)
AMOUNT_CLARIFICATION_ZH = (
    "請提供合理的填充份量，為避免灑出最高只到八分滿，例如小份、半滿或八分滿"
    "（範圍為 0.1 至 0.8）。"
)

ITEM_CLARIFICATION_EN = (
    "Please specify a solid granular item, such as red beans, corn kernels, "
    "chocolate beans, or small candies."
)
AMOUNT_CLARIFICATION_EN = (
    "Please specify a valid fill level up to 80% full (to prevent spilling), "
    "such as a small portion, half full, or 80% full (range 0.1 to 0.8)."
)

def play_beep(is_start: bool = True, fs: int = 44100):
    """產生帶自然餘韻的雙音提示聲（開始：叮咚；結束：咚叮）"""
    freqs = (660, 880) if is_start else (880, 580)
    durations = (0.14, 0.30)   # 第一聲短促清脆，第二聲拉長做出餘韻
    decays = (0.06, 0.09)      # 衰減時間常數

    lead_silence = np.zeros(int(fs * 0.15), dtype=np.float32)  # 前導靜音：喚醒音效晶片
    gap_silence = np.zeros(int(fs * 0.04), dtype=np.float32)   # 音節間隔：讓兩聲分明
    tail_silence = np.zeros(int(fs * 0.15), dtype=np.float32)  # 尾端靜音：防止串流提早截斷尾音

    tones = [lead_silence]
    for i, (f, dur, dec) in enumerate(zip(freqs, durations, decays)):
        t = np.linspace(0, dur, int(fs * dur), endpoint=False)
        # 快起音 + 指數衰減 + 最後 30ms 線性歸零（避免任何爆音或截斷感）
        attack = 1.0 - np.exp(-t / 0.012)
        decay = np.exp(-t / dec)
        tail_fade = np.minimum(1.0, (dur - t) / 0.03)
        envelope = attack * decay * tail_fade

        tones.append((0.4 * envelope * np.sin(2 * np.pi * f * t)).astype(np.float32))
        if i == 0:
            tones.append(gap_silence)

    tones.append(tail_silence)
    chime = np.concatenate(tones)
    sd.play(chime, samplerate=fs, blocking=True)

def make_parser_schema() -> dict[str, Any]:
    """Strict JSON schema for item classification and fill-level extraction."""
    nullable_string = {
        "anyOf": [
            {"type": "string"},
            {"type": "null"},
        ]
    }
    nullable_number = {
        "anyOf": [
            {"type": "number"},
            {"type": "null"},
        ]
    }

    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "language": {
                "type": "string",
                "enum": ["en", "zh"],
            },
            "status": {
                "type": "string",
                "enum": ["extracted", "needs_clarification"],
            },
            "item": nullable_string,
            "item_is_granular": {"type": "boolean"},
            "amount": nullable_string,
            "amount_ratio": nullable_number,
            "clarification": {"type": "string"},
        },
        "required": [
            "language",
            "status",
            "item",
            "item_is_granular",
            "amount",
            "amount_ratio",
            "clarification",
        ],
    }


SYSTEM_PROMPT = """
You are an item-and-fill-level extraction assistant for a mobile manipulator robot.
Extract the requested item and container fill level from the user's transcript.
Do not issue or infer any robot action.

==================================================
0. STRICT LANGUAGE LOCK (HIGHEST PRIORITY)
==================================================

1. Detect the primary language of the user's transcript: "en" (English) or "zh" (Traditional Chinese).
2. Output `"language"` as the VERY FIRST field in the JSON response.
3. Every text field (`item`, `amount`, `clarification`) MUST be strictly in that detected language:
   - If `language` is "en": ALL text fields MUST be in English ONLY. Never output Chinese characters.
   - If `language` is "zh": ALL text fields MUST be in Traditional Chinese ONLY. Never output English words (unless spoken as a proper noun).

==================================================
1. ITEM VALIDATION (PHYSICAL CRITERIA, NO EXHAUSTIVE LIST NEEDED)
==================================================

Accept ANY discrete, solid, loose granular or small-piece item (roughly 2 mm to 3 cm in size) that can reasonably be scooped or poured into a cup/bowl without sticking or dusting.
- Examples include (but are NOT limited to): beans, grains, seeds, nuts, corn kernels, small candies, chocolate beans, small marshmallows, cereal, ice cubes, small building blocks, or small beads.
- Disambiguation rule for sugar/candy: Treat general terms like "sugar", "candy", "糖", or "糖果" as valid small granular candies/sugar pieces (`item_is_granular=true`), UNLESS the user explicitly specifies fine powder ("powdered sugar", "flour", "糖粉", "麵粉") or liquid ("syrup", "糖漿").

Reject items that are:
- Liquids or semi-liquids (water, juice, soup, syrup, paste, sauce)
- Fine powders (flour, powdered sugar, salt powder, cocoa powder, 麵粉, 糖粉)
- Large single objects or whole foods (whole fruits, whole eggs, bread, meat chunks, bottles)
- Non-physical or uncountable abstract concepts

Do not treat an item as granular merely because the user gives a count or weight.
If valid: set `item_is_granular=true` and `item` to a concise name in the transcript's language.
If invalid or missing: set `item_is_granular=false` and `item=null`.

==================================================
2. AMOUNT / FILL-LEVEL VALIDATION (MAX CAP = 0.8)
==================================================

To prevent spilling while the robot moves, the maximum allowed fill ratio is 0.8 (80% full / 八分滿).

The ONLY valid `amount_ratio` values are:
0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8

PORTION EXPRESSIONS:
Use an explicit fill level, count, weight or volume first, even if a portion word
also occurs. Apply the rejection rules below to that explicit quantity.
Otherwise match the whole quantity phrase, case-insensitively, even in short
requests and even when words like "some", "a few", "a little", "a bit", or
"a lot" appear naturally as English determiners before an item. These are valid
quantities, including when the item is missing or invalid.
- Small (0.3): "some", "a little", "a littlle" (typo), "a little bit", "just a little", "a bit", "a tiny bit", "a few", "few", "a couple", "a couple of", "small", "small portion", "a small portion", "一點", "一點點", "一些", "一些些", "少一點", "少許", "少量", "小份", "三分滿" -> amount_ratio=0.3
- Medium (0.5): "medium", "medium portion", "a medium portion", "half", "half full", "half a cup", "半滿", "半杯", "五分滿", "一半", "中份" -> amount_ratio=0.5
- Large / Max (0.8): "large", "large portion", "a large portion", "a lot", "a lot of", "lots of", "plenty", "八分滿", "大份", "多一點", "多些", "很多" -> amount_ratio=0.8

Examples:
- "some rice", "a littlle sugar", "一點紅豆", "綠豆，一點點", "幫我拿一些些紅豆" -> amount_ratio=0.3.
- "Bring me a few chocolate beans" -> amount="a few", amount_ratio=0.3, status="extracted".
- "some water" -> item=null, amount="some", amount_ratio=0.3, status="needs_clarification".
- "多一點米" -> amount="多一點", amount_ratio=0.8. Never match "一點" inside "多一點".
- "some rice, 60% full" -> amount="60% full", amount_ratio=0.6.
- "some rice, 90% full" -> amount=null, amount_ratio=null.

EXPLICIT FILL-LEVEL MAPPINGS (0.1 to 0.8 ONLY):
- English: "10% full" (0.1), "20% full" (0.2), "30% full" (0.3), "40% full" (0.4), "50% full" / "half full" (0.5), "60% full" (0.6), "70% full" (0.7), "80% full" (0.8).
- Traditional Chinese: "一分滿" (0.1), "兩分滿" (0.2), "三分滿" (0.3), "四分滿" (0.4), "五分滿" / "半滿" (0.5), "六分滿" (0.6), "七分滿" (0.7), "八分滿" (0.8).

REJECT THESE AMOUNTS (set `amount=null`, `amount_ratio=null`):
- Anything above 0.8: "0.9", "1.0", "90% full", "100% full", "full", "completely full", "九分滿", "十分滿", "全滿" (exceeds the 0.8 spill-prevention limit).
- Ratios below 0.1 or not in increments of 0.1.
- Exact piece counts ("five beans", "三顆"), weights ("100g"), or volumes ("two spoons").
- Unlisted vague words ("whatever", "normal", "適量", "隨便").

For a valid amount: preserve the user's concise phrase in `amount` (matching `language`) and set `amount_ratio` as a float.

==================================================
3. OUTPUT STATUS & LANGUAGE-MATCHED CLARIFICATION
==================================================

Return `status="extracted"` ONLY when BOTH `item_is_granular=true` and `amount_ratio` is valid (0.1 to 0.8).
Otherwise return `status="needs_clarification"`, keeping whichever field is valid and setting invalid fields to `null`.

Generate `clarification` STRICTLY in the detected `language`:

- When `language` == "en" (English ONLY):
  - Item invalid only: "Please specify a solid granular item, such as red beans, corn kernels, chocolate beans, or small candies."
  - Amount invalid or > 0.8: "Please specify a valid fill level up to 80% full (to prevent spilling), such as a small portion, half full, or 80% full."
  - Both invalid: "Please specify a solid granular item (such as red beans or chocolate beans) and a fill level up to 80% full (such as a small portion or half full)."

- When `language` == "zh" (Traditional Chinese ONLY):
  - Item invalid only: "請提供固體顆粒狀的物品，例如紅豆、綠豆、玉米粒或小糖果。"
  - Amount invalid or > 0.8: "請提供合理的份量，為避免灑出最高只到八分滿，例如小份、半滿或八分滿（範圍為 0.1 至 0.8）。"
  - Both invalid: "請提供固體顆粒狀的物品（例如紅豆或小糖果）以及八分滿以內的份量（例如小份、半滿或八分滿）。"
"""


SMALL_AMOUNTS = {
    "some", "a little", "a littlle", "a little bit", "just a little",
    "a bit", "a tiny bit", "a few", "few", "a couple", "a couple of",
    "一點", "一點點", "一些", "一些些", "少一點", "少許", "少量",
}


def small_amount_phrase(transcript: str, item: str | None, amount: Any) -> str | None:
    """If the model omitted the amount, accept only a simple request with no extra quantity."""
    if isinstance(amount, str) and amount.strip():
        phrase = amount.strip()
    else:
        phrase = transcript.strip(" \t\n.,!?，。！？")
        phrase = re.sub(
            r"^(?:MIRA[，, ]*)?(?:(?:請)?(?:幫我拿|給我|我要)|(?:please )?(?:bring me |give me |I want ))?",
            "", phrase, flags=re.IGNORECASE,
        )
        if item:
            name = re.escape(item)
            phrase = re.sub(
                rf"^{name}[，, ]*|[，, ]*的?{name}$", "", phrase,
                count=1, flags=re.IGNORECASE,
            ).strip()
    return phrase if " ".join(phrase.casefold().split()) in SMALL_AMOUNTS else None


def validate_fill_ratio(value: Any) -> float | None:
    """Return a normalized float only for ratios 0.1..0.8 in steps of 0.1."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None

    if not math.isfinite(float(value)):
        return None

    try:
        ratio = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None

    if ratio < Decimal("0.1") or ratio > Decimal("0.8"):
        return None

    # Allow only exact tenths, with a tiny tolerance for model float output.
    scaled = ratio * Decimal("10")
    nearest_integer = scaled.to_integral_value()
    if abs(scaled - nearest_integer) > Decimal("0.000001"):
        return None

    return float(nearest_integer / Decimal("10"))


_FORBIDDEN_AMOUNT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(90|100)\s*%", re.IGNORECASE),
    re.compile(r"\b(0\.9|1\.0)\b"),
    re.compile(r"(?<!half\s)(?<!\d0%\s)\bfull\b", re.IGNORECASE),
    re.compile(r"九分滿|十分滿|全滿|裝滿"),
    re.compile(
        r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
        r"(beans?|candies|candy|kernels?|pieces?|spoons?|spoonfuls?|grams?|g|kg|ml|oz)\b",
        re.IGNORECASE,
    ),
    re.compile(r"[一二兩三四五六七八九十\d]+\s*(顆|粒|克|公克|公斤|湯匙|匙|毫升)"),
)

_WHITELIST_AMOUNT_PATTERNS: tuple[tuple[re.Pattern[str], float], ...] = (
    # Specific multi-character / multi-word phrases first so substrings like "一點"
    # cannot shadow "多一點" (0.8) or "一點點" (0.3), and "一些些" precedes "一些".
    (re.compile(r"\ba\s+small\s+portion\b", re.IGNORECASE), 0.3),
    (re.compile(r"\bsmall\s+portion\b", re.IGNORECASE), 0.3),
    (re.compile(r"\ba\s+little\s+bit\b", re.IGNORECASE), 0.3),
    (re.compile(r"\bjust\s+a\s+little\b", re.IGNORECASE), 0.3),
    (re.compile(r"\ba\s+tiny\s+bit\b", re.IGNORECASE), 0.3),
    (re.compile(r"\ba\s+littlle\b", re.IGNORECASE), 0.3),
    (re.compile(r"\ba\s+little\b", re.IGNORECASE), 0.3),
    (re.compile(r"\ba\s+bit\b", re.IGNORECASE), 0.3),
    (re.compile(r"\ba\s+few\b", re.IGNORECASE), 0.3),
    (re.compile(r"\ba\s+couple(\s+of)?\b", re.IGNORECASE), 0.3),
    (re.compile(r"\ba\s+medium\s+portion\b", re.IGNORECASE), 0.5),
    (re.compile(r"\bmedium\s+portion\b", re.IGNORECASE), 0.5),
    (re.compile(r"\bhalf\s+full\b", re.IGNORECASE), 0.5),
    (re.compile(r"\bhalf\s+a\s+cup\b", re.IGNORECASE), 0.5),
    (re.compile(r"\ba\s+large\s+portion\b", re.IGNORECASE), 0.8),
    (re.compile(r"\blarge\s+portion\b", re.IGNORECASE), 0.8),
    (re.compile(r"\ba\s+lot(\s+of)?\b", re.IGNORECASE), 0.8),
    (re.compile(r"\blots\s+of\b", re.IGNORECASE), 0.8),
    (re.compile(r"\bplenty(\s+of)?\b", re.IGNORECASE), 0.8),
    (re.compile(r"一點點"), 0.3),
    (re.compile(r"少一點"), 0.3),
    (re.compile(r"多一點"), 0.8),
    (re.compile(r"一些些"), 0.3),
    # Single-word / short phrases
    (re.compile(r"\bfew\b", re.IGNORECASE), 0.3),
    (re.compile(r"\bsome\b", re.IGNORECASE), 0.3),
    (re.compile(r"\bsmall\b", re.IGNORECASE), 0.3),
    (re.compile(r"少許"), 0.3),
    (re.compile(r"少量"), 0.3),
    (re.compile(r"小份"), 0.3),
    (re.compile(r"三分滿"), 0.3),
    (re.compile(r"一點"), 0.3),
    (re.compile(r"一些"), 0.3),
    (re.compile(r"\bmedium\b", re.IGNORECASE), 0.5),
    (re.compile(r"\bhalf\b", re.IGNORECASE), 0.5),
    (re.compile(r"半滿"), 0.5),
    (re.compile(r"半杯"), 0.5),
    (re.compile(r"五分滿"), 0.5),
    (re.compile(r"一半"), 0.5),
    (re.compile(r"中份"), 0.5),
    (re.compile(r"\blarge\b", re.IGNORECASE), 0.8),
    (re.compile(r"八分滿"), 0.8),
    (re.compile(r"大份"), 0.8),
    (re.compile(r"多些"), 0.8),
    (re.compile(r"很多"), 0.8),
)


def extract_whitelisted_amount_fallback(
    transcript: str,
) -> tuple[str, float] | None:
    """Deterministic fallback for spoken portion phrases missed by the LLM."""
    text = transcript.strip()
    if not text:
        return None

    for pattern in _FORBIDDEN_AMOUNT_PATTERNS:
        if pattern.search(text):
            return None

    for pattern, ratio in _WHITELIST_AMOUNT_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(0), ratio

    return None


def compute_rms(samples: np.ndarray) -> float:
    """Compute AC-coupled normalized RMS amplitude in [0.0, 1.0] for int16 PCM."""
    if samples.size == 0:
        return 0.0
    normalized = samples.astype(np.float32) / 32768.0
    centered = normalized - float(np.mean(normalized))
    return float(np.sqrt(np.mean(centered * centered)))


class UtteranceVAD:
    """Adaptive energy-based VAD that waits and ends on silence, cap, or key press."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE_HZ,
        chunk_sec: float = DEFAULT_CHUNK_SEC,
        silence_seconds: float = DEFAULT_SILENCE_SECONDS,
        min_speech_seconds: float = DEFAULT_MIN_SPEECH_SECONDS,
        pre_speech_seconds: float = DEFAULT_PRE_SPEECH_SECONDS,
        max_speech_seconds: float = DEFAULT_MAX_SPEECH_SECONDS,
        vad_threshold: float = 0.0,
        ambient_calibration_seconds: float = DEFAULT_AMBIENT_CALIBRATION_SECONDS,
        min_auto_threshold: float = DEFAULT_MIN_AUTO_THRESHOLD,
        noise_multiplier: float = DEFAULT_NOISE_MULTIPLIER,
        start_consecutive_chunks: int = DEFAULT_START_CONSECUTIVE_CHUNKS,
        tail_keep_seconds: float = DEFAULT_TAIL_KEEP_SECONDS,
        initial_ambient_rms: float | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.chunk_sec = chunk_sec
        self.silence_seconds = silence_seconds
        self.min_speech_seconds = min_speech_seconds
        self.pre_speech_seconds = pre_speech_seconds
        self.max_speech_seconds = max_speech_seconds
        self.vad_threshold = float(vad_threshold)
        self.ambient_calibration_seconds = ambient_calibration_seconds
        self.min_auto_threshold = min_auto_threshold
        self.noise_multiplier = noise_multiplier
        self.start_consecutive_chunks = max(1, int(start_consecutive_chunks))
        self.tail_keep_seconds = tail_keep_seconds

        self.auto_threshold = self.vad_threshold <= 0
        pre_chunks = max(1, int(round(pre_speech_seconds / chunk_sec)))
        wait_cap_sec = max_speech_seconds if max_speech_seconds > 0 else 15.0
        wait_chunks = max(pre_chunks, int(round(wait_cap_sec / chunk_sec)))
        self.pre_speech_buffer: deque[np.ndarray] = deque(maxlen=pre_chunks)
        self.wait_buffer: deque[np.ndarray] = deque(maxlen=wait_chunks)
        self.calibration_chunks = (
            max(0, int(round(ambient_calibration_seconds / chunk_sec)))
            if self.auto_threshold
            else 0
        )
        self._calibration_rms: list[float] = []
        self.recorded_chunks: list[np.ndarray] = []

        self.consecutive_loud_chunks = 0
        self._consecutive_active_chunks = 0
        self._speech_ref_rms = 0.0
        self.speech_sec = 0.0
        self.silent_sec = 0.0
        self.utterance_sec = 0.0
        self.ambient_rms = 0.0
        self.stop_reason = ""

        if self.auto_threshold and initial_ambient_rms is not None:
            self.calibration_chunks = 0
            self.ambient_rms = max(0.0, float(initial_ambient_rms))
            self.state = "WAITING_FOR_SPEECH"
            self._update_auto_thresholds()
        elif self.auto_threshold and self.calibration_chunks > 0:
            self.state = "CALIBRATING"
            self.start_threshold = min_auto_threshold
            self.stop_threshold = min_auto_threshold * 0.72
        elif self.auto_threshold:
            self.state = "WAITING_FOR_SPEECH"
            self.start_threshold = min_auto_threshold
            self.stop_threshold = min_auto_threshold * 0.72
        else:
            self.state = "WAITING_FOR_SPEECH"
            self.start_threshold = self.vad_threshold
            self.stop_threshold = self.vad_threshold * 0.72

    def _update_auto_thresholds(self) -> None:
        self.start_threshold = max(
            self.min_auto_threshold,
            self.ambient_rms * self.noise_multiplier,
        )
        self.stop_threshold = max(
            self.ambient_rms * 1.8,
            self.start_threshold * 0.72,
        )

    def feed(self, chunk: np.ndarray) -> bool:
        """Feed one int16 PCM chunk; return True once a complete utterance ends."""
        if self.state == "DONE":
            return True

        samples = np.asarray(chunk, dtype=np.int16).reshape(-1).copy()
        rms = compute_rms(samples)

        if self.state == "CALIBRATING":
            self.pre_speech_buffer.append(samples)
            self.wait_buffer.append(samples)
            self._calibration_rms.append(rms)
            if len(self._calibration_rms) >= self.calibration_chunks:
                median_rms = float(np.median(self._calibration_rms))
                p90_rms = float(np.percentile(self._calibration_rms, 90))
                self.ambient_rms = max(median_rms, p90_rms * 0.9)
                self._update_auto_thresholds()
                self.state = "WAITING_FOR_SPEECH"
            return False

        if self.state == "WAITING_FOR_SPEECH":
            self.pre_speech_buffer.append(samples)
            self.wait_buffer.append(samples)
            if rms >= self.start_threshold:
                self.consecutive_loud_chunks += 1
                if self.consecutive_loud_chunks >= self.start_consecutive_chunks:
                    self.state = "RECORDING_SPEECH"
                    self.recorded_chunks = list(self.pre_speech_buffer)
                    self.speech_sec = (
                        self.consecutive_loud_chunks * self.chunk_sec
                    )
                    self.utterance_sec = self.speech_sec
                    self.silent_sec = 0.0
                    self._consecutive_active_chunks = 0
                    self._speech_ref_rms = max(self.start_threshold, rms)
            else:
                self.consecutive_loud_chunks = 0
                if self.auto_threshold:
                    self.ambient_rms = 0.98 * self.ambient_rms + 0.02 * rms
                    self._update_auto_thresholds()
            return False

        # self.state == "RECORDING_SPEECH"
        self.recorded_chunks.append(samples)
        self.utterance_sec += self.chunk_sec

        effective_stop = self.stop_threshold
        if self.speech_sec + 1e-9 >= 0.25:
            effective_stop = max(
                self.stop_threshold,
                min(self._speech_ref_rms * 0.18, self.start_threshold * 1.5),
            )

        if rms >= effective_stop:
            self._consecutive_active_chunks += 1
            self.speech_sec += self.chunk_sec
            self._speech_ref_rms = (
                0.85 * self._speech_ref_rms + 0.15 * min(rms, 0.5)
            )
            if self._consecutive_active_chunks >= 2:
                self.silent_sec = 0.0
            else:
                self.silent_sec += self.chunk_sec
        else:
            self._consecutive_active_chunks = 0
            self.silent_sec += self.chunk_sec

        if (
            self.max_speech_seconds > 0
            and self.utterance_sec + 1e-9 >= self.max_speech_seconds
        ):
            self.stop_reason = "max_speech"
            self.state = "DONE"
            return True

        if self.silent_sec + 1e-9 >= self.silence_seconds:
            if self.speech_sec + 1e-9 < self.min_speech_seconds:
                # Ignore brief bumps/clicks and resume continuous waiting.
                self.state = "WAITING_FOR_SPEECH"
                self.recorded_chunks = []
                self.speech_sec = 0.0
                self.silent_sec = 0.0
                self.utterance_sec = 0.0
                self.consecutive_loud_chunks = 0
                self._consecutive_active_chunks = 0
                self._speech_ref_rms = 0.0
                self.pre_speech_buffer.append(samples)
                self.wait_buffer.append(samples)
                return False

            silent_chunks = int(round(self.silent_sec / self.chunk_sec))
            keep_tail_chunks = max(
                0, int(round(self.tail_keep_seconds / self.chunk_sec))
            )
            trim_chunks = max(0, silent_chunks - keep_tail_chunks)
            if 0 < trim_chunks < len(self.recorded_chunks):
                self.recorded_chunks = self.recorded_chunks[:-trim_chunks]

            self.stop_reason = "silence"
            self.state = "DONE"
            return True

        return False

    def get_live_audio(self) -> np.ndarray:
        """Return a snapshot of currently recorded speech samples (thread-safe copy)."""
        chunks = list(self.recorded_chunks)
        if not chunks:
            return np.zeros(0, dtype=np.int16)
        return np.concatenate(chunks).astype(np.int16, copy=False)

    def force_finalize(self, reason: str = "key_press") -> np.ndarray:
        """Stop immediately (key press or wait timeout), preserving buffered audio."""
        if not self.recorded_chunks and self.wait_buffer:
            self.recorded_chunks = list(self.wait_buffer)
            self.utterance_sec = len(self.recorded_chunks) * self.chunk_sec
        self.stop_reason = reason
        self.state = "DONE"
        return self.get_audio()

    def get_audio(self) -> np.ndarray:
        """Return captured utterance samples as a 1D int16 numpy array."""
        if not self.recorded_chunks:
            return np.zeros(0, dtype=np.int16)
        return np.concatenate(self.recorded_chunks).astype(
            np.int16, copy=False
        )


def _write_wav(destination: Path, samples: np.ndarray) -> None:
    """Write 1D int16 mono PCM samples to a 48 kHz WAV file."""
    with wave.open(str(destination), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)  # int16
        wav_file.setframerate(SAMPLE_RATE_HZ)
        wav_file.writeframes(samples.tobytes())


def record_wav(destination: Path, seconds: float, device: str | None) -> None:
    """Capture fixed-duration mono 48 kHz PCM from the input device."""
    if seconds <= 0:
        raise ValueError("--seconds must be greater than zero")

    frames = int(seconds * SAMPLE_RATE_HZ)
    selected_device: str | int | None = (
        int(device) if device and device.isdigit() else device
    )
    print(f"Recording for {seconds:g} seconds. Speak now...", file=sys.stderr)
    play_beep(is_start=True)   # 「叮咚」：播完這聲的瞬間立刻開始收音

    try:
        samples = sd.rec(
            frames,
            samplerate=SAMPLE_RATE_HZ,
            channels=1,
            dtype="int16",
            device=selected_device,
        )
        sd.wait()
        play_beep(is_start=False)  # 「咚叮」：5 秒一到立刻提醒使用者已錄完，接著送 Whisper 辨識
    except Exception as exc:  # device errors differ across operating systems
        raise RuntimeError(f"Microphone recording failed: {exc}") from exc

    _write_wav(destination, samples)


def calibrate_ambient_rms(
    device: str | None,
    duration_seconds: float = 0.3,
) -> float:
    """Measure median ambient RMS once before starting an interactive loop."""
    if duration_seconds < 0:
        raise ValueError("duration_seconds cannot be negative")
    if duration_seconds == 0:
        return 0.0

    block_frames = max(1, int(round(SAMPLE_RATE_HZ * DEFAULT_CHUNK_SEC)))
    chunks_to_read = max(1, int(round(duration_seconds / DEFAULT_CHUNK_SEC)))
    selected_device: str | int | None = (
        int(device) if device and device.isdigit() else device
    )

    rms_values: list[float] = []
    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE_HZ,
            channels=1,
            dtype="int16",
            blocksize=block_frames,
            device=selected_device,
        ) as stream:
            for _ in range(chunks_to_read):
                chunk, _overflowed = stream.read(block_frames)
                rms_values.append(compute_rms(chunk[:, 0]))
    except Exception as exc:
        raise RuntimeError(f"Microphone calibration failed: {exc}") from exc

    if not rms_values:
        return 0.0
    median_rms = float(np.median(rms_values))
    p90_rms = float(np.percentile(rms_values, 90))
    return max(median_rms, p90_rms * 0.9)


def _encode_wav_bytes(samples: np.ndarray) -> bytes:
    """Encode 1D int16 mono PCM samples into an in-memory WAV byte buffer."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE_HZ)
        wav_file.writeframes(samples.tobytes())
    return buf.getvalue()


class StopKeyWatcher:
    """Non-blocking Enter/Space key watcher for Windows and Linux terminals."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._active = False
        self._fd: int | None = None
        self._old_termios: Any = None

    def __enter__(self) -> "StopKeyWatcher":
        if not self.enabled:
            return self
        try:
            if not sys.stdin or not sys.stdin.isatty():
                return self
        except Exception:
            return self

        if sys.platform == "win32":
            try:
                import msvcrt

                while msvcrt.kbhit():
                    msvcrt.getwch()
                self._active = True
            except Exception:
                self._active = False
            return self

        try:
            import select
            import termios
            import tty

            fd = sys.stdin.fileno()
            old_settings = termios.tcgetattr(fd)
            tty.setcbreak(fd)
            while select.select([fd], [], [], 0)[0]:
                os.read(fd, 64)
            self._fd = fd
            self._old_termios = old_settings
            self._active = True
        except Exception:
            self._active = False
        return self

    def check_stopped(self) -> bool:
        """Return True if Enter or Space was pressed; raise KeyboardInterrupt on Ctrl+C."""
        if not self._active:
            return False

        if sys.platform == "win32":
            import msvcrt

            while msvcrt.kbhit():
                ch = msvcrt.getwch()
                if ch == "\x03":
                    raise KeyboardInterrupt
                if ch in ("\r", "\n", " "):
                    return True
            return False

        import select

        if self._fd is None:
            return False
        while select.select([self._fd], [], [], 0)[0]:
            data = os.read(self._fd, 1)
            if not data:
                break
            if data == b"\x03":
                raise KeyboardInterrupt
            if data in (b"\r", b"\n", b" "):
                return True
        return False

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._fd is not None and self._old_termios is not None:
            try:
                import termios

                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_termios)
            except Exception:
                pass
        self._active = False
        self._fd = None
        self._old_termios = None


class LiveTranscriptWorker:
    """Background daemon that prints Siri-like partial transcripts while recording."""

    def __init__(
        self,
        client: OpenAI,
        get_audio_fn: Any,
        language: str | None = None,
        interval_sec: float = DEFAULT_LIVE_TRANSCRIPT_INTERVAL,
    ) -> None:
        self.client = client
        self.get_audio_fn = get_audio_fn
        self.language = language
        self.interval_sec = max(0.5, float(interval_sec))
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_sample_count = 0
        self._last_text = ""
        self._last_line_len = 0
        self._printed_any = False

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run, name="mira_live_transcript", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        min_samples = int(0.8 * SAMPLE_RATE_HZ)
        last_req_t = time.monotonic() - self.interval_sec + 0.6

        while not self._stop_event.wait(0.15):
            now = time.monotonic()
            if now - last_req_t < self.interval_sec:
                continue

            audio = self.get_audio_fn()
            if audio.size < min_samples or audio.size <= self._last_sample_count:
                continue

            last_req_t = now
            self._last_sample_count = int(audio.size)
            try:
                wav_bytes = _encode_wav_bytes(audio)
                request: dict[str, Any] = {
                    "model": TRANSCRIPTION_MODEL,
                    "file": ("live.wav", wav_bytes, "audio/wav"),
                    "timeout": 4.0,
                }
                if self.language:
                    request["language"] = self.language
                response = self.client.audio.transcriptions.create(**request)
                text = response.text.strip()
            except Exception:
                continue

            if self._stop_event.is_set() or not text or text == self._last_text:
                continue

            self._last_text = text
            line = f"[即時辨識]: {text}"
            pad = " " * max(0, self._last_line_len - len(line))
            sys.stderr.write(f"\r{line}{pad}")
            sys.stderr.flush()
            self._last_line_len = len(line)
            self._printed_any = True

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=0.25)
        if self._printed_any:
            sys.stderr.write("\n")
            sys.stderr.flush()
            self._printed_any = False


def record_wav_until_silence(
    destination: Path,
    device: str | None,
    silence_seconds: float = DEFAULT_SILENCE_SECONDS,
    min_speech_seconds: float = DEFAULT_MIN_SPEECH_SECONDS,
    pre_speech_seconds: float = DEFAULT_PRE_SPEECH_SECONDS,
    max_speech_seconds: float = DEFAULT_MAX_SPEECH_SECONDS,
    vad_threshold: float = 0.0,
    ambient_calibration_seconds: float = DEFAULT_AMBIENT_CALIBRATION_SECONDS,
    initial_ambient_rms: float | None = None,
    play_start_chime: bool = True,
    play_end_chime: bool = True,
    max_listen_seconds: float = DEFAULT_MAX_LISTEN_SECONDS,
    allow_key_stop: bool = True,
    live_transcript_client: OpenAI | None = None,
    live_transcript_language: str | None = None,
    live_transcript_interval: float = DEFAULT_LIVE_TRANSCRIPT_INTERVAL,
) -> dict[str, Any]:
    """Keep microphone open and stop on silence, max duration, or Enter/Space."""
    if silence_seconds <= 0:
        raise ValueError("--silence-seconds must be greater than zero")
    if min_speech_seconds < 0:
        raise ValueError("--min-speech-seconds cannot be negative")
    if pre_speech_seconds < 0:
        raise ValueError("--pre-speech-seconds cannot be negative")
    if max_speech_seconds < 0:
        raise ValueError("--max-speech-seconds cannot be negative")
    if max_listen_seconds < 0:
        raise ValueError("--max-listen-seconds cannot be negative")
    if vad_threshold < 0:
        raise ValueError("--vad-threshold cannot be negative")
    if ambient_calibration_seconds < 0:
        raise ValueError("--ambient-calibration-seconds cannot be negative")
    if live_transcript_interval <= 0:
        raise ValueError("--live-transcript-interval must be greater than zero")

    block_frames = max(1, int(round(SAMPLE_RATE_HZ * DEFAULT_CHUNK_SEC)))
    selected_device: str | int | None = (
        int(device) if device and device.isdigit() else device
    )

    vad = UtteranceVAD(
        sample_rate=SAMPLE_RATE_HZ,
        chunk_sec=DEFAULT_CHUNK_SEC,
        silence_seconds=silence_seconds,
        min_speech_seconds=min_speech_seconds,
        pre_speech_seconds=pre_speech_seconds,
        max_speech_seconds=max_speech_seconds,
        vad_threshold=vad_threshold,
        ambient_calibration_seconds=ambient_calibration_seconds,
        initial_ambient_rms=initial_ambient_rms,
    )

    if play_start_chime:
        play_beep(is_start=True)
        time.sleep(0.15)  # 避免環境殘留的叮咚餘音影響背景音量校準

    stop_hints = [f"靜音結束={silence_seconds:g}s"]
    if max_speech_seconds > 0:
        stop_hints.append(f"單次最長={max_speech_seconds:g}s")
    if max_listen_seconds > 0:
        stop_hints.append(f"總等待上限={max_listen_seconds:g}s")
    if allow_key_stop:
        stop_hints.append("按 [Enter/空白鍵] 立即停止")
    hint_text = ", ".join(stop_hints)

    listening_announced = False
    if vad.state == "CALIBRATING":
        print("正在校準環境背景音量...", file=sys.stderr)
    else:
        print(
            f"持續聆聽中，請開始說話...（背景底噪 RMS={vad.ambient_rms:.4f}, "
            f"觸發門檻={vad.start_threshold:.4f}, {hint_text}）",
            file=sys.stderr,
        )
        listening_announced = True

    live_worker: LiveTranscriptWorker | None = None
    listen_start_t = time.monotonic()

    try:
        with StopKeyWatcher(enabled=allow_key_stop) as key_watcher:
            with sd.InputStream(
                samplerate=SAMPLE_RATE_HZ,
                channels=1,
                dtype="int16",
                blocksize=block_frames,
                device=selected_device,
            ) as stream:
                while True:
                    if key_watcher.check_stopped():
                        vad.force_finalize("key_press")
                        break

                    if (
                        max_listen_seconds > 0
                        and (time.monotonic() - listen_start_t) >= max_listen_seconds
                    ):
                        vad.force_finalize("max_listen")
                        break

                    prev_state = vad.state
                    chunk, _overflowed = stream.read(block_frames)
                    done = vad.feed(chunk[:, 0])

                    if (
                        prev_state == "CALIBRATING"
                        and vad.state == "WAITING_FOR_SPEECH"
                        and not listening_announced
                    ):
                        print(
                            f"持續聆聽中，請開始說話...（背景底噪 RMS={vad.ambient_rms:.4f}, "
                            f"觸發門檻={vad.start_threshold:.4f}, {hint_text}）",
                            file=sys.stderr,
                        )
                        listening_announced = True
                    elif (
                        prev_state == "WAITING_FOR_SPEECH"
                        and vad.state == "RECORDING_SPEECH"
                    ):
                        print("偵測到語音，錄音中...", file=sys.stderr)
                        if (
                            live_transcript_client is not None
                            and live_worker is None
                        ):
                            live_worker = LiveTranscriptWorker(
                                live_transcript_client,
                                vad.get_live_audio,
                                language=live_transcript_language,
                                interval_sec=live_transcript_interval,
                            )
                            live_worker.start()
                    elif (
                        prev_state == "RECORDING_SPEECH"
                        and vad.state == "WAITING_FOR_SPEECH"
                    ):
                        if live_worker is not None:
                            live_worker.stop()
                            live_worker = None
                        print("偵測到短暫雜音，繼續聆聽...", file=sys.stderr)

                    if done:
                        break
    except KeyboardInterrupt:
        raise
    except Exception as exc:  # device errors differ across operating systems
        raise RuntimeError(f"Microphone recording failed: {exc}") from exc
    finally:
        if live_worker is not None:
            live_worker.stop()

    audio = vad.get_audio()
    duration_sec = audio.size / SAMPLE_RATE_HZ
    mean_rms = compute_rms(audio)
    peak_rms = (
        float(np.max(np.abs(audio.astype(np.float32) / 32768.0)))
        if audio.size > 0
        else 0.0
    )
    reason_labels = {
        "silence": "靜音自動結束",
        "max_speech": f"達到單次最長 {max_speech_seconds:g}s 上限",
        "key_press": "手動按鍵立即結束",
        "max_listen": f"達到總等待 {max_listen_seconds:g}s 上限",
    }
    reason_text = reason_labels.get(vad.stop_reason, "停止錄音")
    print(
        f"停止錄音（原因：{reason_text}｜總長度 {duration_sec:.2f}s, "
        f"有效語音 {vad.speech_sec:.2f}s, 最大振幅={peak_rms:.4f}, "
        f"觸發門檻={vad.start_threshold:.4f}, 靜音門檻={vad.stop_threshold:.4f}）。",
        file=sys.stderr,
    )

    if play_end_chime:
        play_beep(is_start=False)

    _write_wav(destination, audio)
    return {
        "duration_sec": duration_sec,
        "speech_sec": vad.speech_sec,
        "mean_rms": mean_rms,
        "peak_rms": peak_rms,
        "ambient_rms": vad.ambient_rms,
        "start_threshold": vad.start_threshold,
        "stop_threshold": vad.stop_threshold,
        "stop_reason": vad.stop_reason,
    }


def transcribe(
    client: OpenAI,
    audio_path: Path,
    language: str | None,
) -> str:
    """Transcribe a WAV/audio file using the OpenAI transcription API."""
    audio_file = audio_path.open("rb")
    try:
        request: dict[str, Any] = {
            "model": TRANSCRIPTION_MODEL,
            "file": audio_file,
        }
        if language:
            request["language"] = language
        response = client.audio.transcriptions.create(**request)
    finally:
        audio_file.close()

    text = response.text.strip()
    if not text:
        print("[Whisper 接收文字]: (空白，未辨識到任何文字)", file=sys.stderr)
        raise EmptyTranscriptError(
            "The transcription was empty; please repeat the command."
        )
    print(f"[Whisper 接收文字]: {text}", file=sys.stderr)
    return text


def parse_request(client: OpenAI, transcript: str) -> dict[str, Any]:
    """Extract fields with the LLM, then independently validate the result."""
    completion = client.chat.completions.create(
        model=PARSER_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": transcript},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "mira_item_fill_level_extraction",
                "strict": True,
                "schema": make_parser_schema(),
            },
        },
    )

    content = completion.choices[0].message.content
    if not content:
        raise RuntimeError("The parser returned no JSON.")

    parsed = json.loads(content)

    # Validate the item independently of the model's status field.
    raw_item = parsed.get("item")
    item_is_granular = parsed.get("item_is_granular") is True
    valid_item = (
        item_is_granular
        and isinstance(raw_item, str)
        and bool(raw_item.strip())
    )
    item = raw_item.strip() if valid_item else None

    # Validate the ratio in Python. Do not trust the model's status.
    amount_ratio = validate_fill_ratio(parsed.get("amount_ratio"))
    raw_amount = parsed.get("amount")
    small = small_amount_phrase(transcript, item, raw_amount)
    if small is not None and (amount_ratio is not None or parsed.get("amount_ratio") is None):
        raw_amount = small
        amount_ratio = 0.3
    valid_amount = (
        amount_ratio is not None
        and isinstance(raw_amount, str)
        and bool(raw_amount.strip())
    )
    amount = raw_amount.strip() if valid_amount else None

    if not valid_amount and parsed.get("amount_ratio") is None:
        fallback = extract_whitelisted_amount_fallback(transcript)
        if fallback is not None:
            amount, amount_ratio = fallback
            valid_amount = True

    detected_lang = "en" if parsed.get("language") == "en" else "zh"

    if valid_item and valid_amount:
        return {
            "language": detected_lang,
            "status": "extracted",
            "item": item,
            "amount": amount,
            "amount_ratio": amount_ratio,
            "clarification": "",
        }

    is_en = detected_lang == "en"
    item_msg = ITEM_CLARIFICATION_EN if is_en else ITEM_CLARIFICATION_ZH
    amount_msg = AMOUNT_CLARIFICATION_EN if is_en else AMOUNT_CLARIFICATION_ZH

    clarification_parts: list[str] = []
    if not valid_item:
        clarification_parts.append(item_msg)
    if not valid_amount:
        clarification_parts.append(amount_msg)

    return {
        "language": detected_lang,
        "status": "needs_clarification",
        "item": item,
        "amount": amount,
        "amount_ratio": amount_ratio if valid_amount else None,
        "clarification": " ".join(clarification_parts),
    }


def build_extraction_json(
    transcript: str,
    parsed: dict[str, Any],
) -> dict[str, Any]:
    """Build the version 1.0, action-free hand-off JSON."""
    return {
        "schema_version": "1.0",
        "source": "voice",
        "language": parsed.get("language", "zh"),
        "transcript": transcript,
        "status": parsed["status"],
        "item": parsed["item"],
        "amount": parsed["amount"],
        "amount_ratio": parsed["amount_ratio"],
        "clarification": parsed["clarification"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Microphone command to granular item and fill-level JSON"
    )
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument(
        "--text",
        help="Use this transcript instead of recording audio.",
    )
    input_group.add_argument(
        "--audio",
        type=Path,
        help="Transcribe an existing WAV/audio file instead of recording.",
    )
    parser.add_argument(
        "--listen-mode",
        choices=["auto", "fixed"],
        default="auto",
        help="Recording mode: 'auto' waits continuously and stops on silence, 'fixed' records --seconds (default: auto).",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=5.0,
        help="Microphone recording duration when --listen-mode fixed (default: 5).",
    )
    parser.add_argument(
        "--silence-seconds",
        type=float,
        default=DEFAULT_SILENCE_SECONDS,
        help=f"Seconds of silence after speech before stopping in auto mode (default: {DEFAULT_SILENCE_SECONDS}).",
    )
    parser.add_argument(
        "--min-speech-seconds",
        type=float,
        default=DEFAULT_MIN_SPEECH_SECONDS,
        help=f"Minimum speech duration in auto mode to filter short clicks (default: {DEFAULT_MIN_SPEECH_SECONDS}).",
    )
    parser.add_argument(
        "--pre-speech-seconds",
        type=float,
        default=DEFAULT_PRE_SPEECH_SECONDS,
        help=f"Audio kept before speech onset in auto mode (default: {DEFAULT_PRE_SPEECH_SECONDS}).",
    )
    parser.add_argument(
        "--max-speech-seconds",
        type=float,
        default=DEFAULT_MAX_SPEECH_SECONDS,
        help=f"Max seconds for a single utterance in auto mode, 0 to disable (default: {DEFAULT_MAX_SPEECH_SECONDS}).",
    )
    parser.add_argument(
        "--max-listen-seconds",
        type=float,
        default=DEFAULT_MAX_LISTEN_SECONDS,
        help="Total listening timeout seconds in auto mode, 0 to wait indefinitely (default: 0).",
    )
    parser.add_argument(
        "--no-key-stop",
        action="store_true",
        help="Disable pressing Enter/Space to stop recording early in auto mode.",
    )
    parser.add_argument(
        "--no-live-transcript",
        action="store_true",
        help="Disable Siri-like live partial transcription while recording.",
    )
    parser.add_argument(
        "--live-transcript-interval",
        type=float,
        default=DEFAULT_LIVE_TRANSCRIPT_INTERVAL,
        help=f"Seconds between live partial transcript updates (default: {DEFAULT_LIVE_TRANSCRIPT_INTERVAL}).",
    )
    parser.add_argument(
        "--vad-threshold",
        type=float,
        default=0.0,
        help="Normalized RMS speech threshold in auto mode; 0 auto-calibrates ambient noise (default: 0).",
    )
    parser.add_argument(
        "--ambient-calibration-seconds",
        type=float,
        default=DEFAULT_AMBIENT_CALIBRATION_SECONDS,
        help=f"Seconds to sample ambient noise when --vad-threshold=0 (default: {DEFAULT_AMBIENT_CALIBRATION_SECONDS}).",
    )
    parser.add_argument(
        "--device",
        help="sounddevice input-device name or numeric ID.",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List microphone devices and exit.",
    )
    parser.add_argument(
        "--language",
        default="zh",
        help="Transcription language hint, or '' for auto-detect (default: zh).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("command.json"),
        help="JSON output path (default: command.json).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.list_devices:
        try:
            print(sd.query_devices())
            return 0
        except Exception as exc:
            print(f"Could not list microphone devices: {exc}", file=sys.stderr)
            return 1

    if not os.environ.get("OPENAI_API_KEY"):
        print(
            "OPENAI_API_KEY is not set. Export it before running this program.",
            file=sys.stderr,
        )
        return 2

    client = OpenAI()

    try:
        if args.text:
            transcript = args.text.strip()
            if not transcript:
                raise ValueError("--text cannot be empty")
            parsed = parse_request(client, transcript)

        elif args.audio:
            if not args.audio.is_file():
                raise FileNotFoundError(
                    f"Audio file not found: {args.audio}"
                )
            transcript = transcribe(
                client,
                args.audio,
                args.language or None,
            )
            parsed = parse_request(client, transcript)

        else:
            with tempfile.TemporaryDirectory(
                prefix="mira_voice_"
            ) as temp_dir:
                audio_path = Path(temp_dir) / "command.wav"
                if args.listen_mode == "fixed":
                    record_wav(audio_path, args.seconds, args.device)
                else:
                    record_wav_until_silence(
                        audio_path,
                        args.device,
                        silence_seconds=args.silence_seconds,
                        min_speech_seconds=args.min_speech_seconds,
                        pre_speech_seconds=args.pre_speech_seconds,
                        max_speech_seconds=args.max_speech_seconds,
                        vad_threshold=args.vad_threshold,
                        ambient_calibration_seconds=args.ambient_calibration_seconds,
                        max_listen_seconds=args.max_listen_seconds,
                        allow_key_stop=not args.no_key_stop,
                        live_transcript_client=None if args.no_live_transcript else client,
                        live_transcript_language=args.language or None,
                        live_transcript_interval=args.live_transcript_interval,
                    )
                transcript = transcribe(
                    client,
                    audio_path,
                    args.language or None,
                )
            parsed = parse_request(client, transcript)

        command = build_extraction_json(transcript, parsed)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(command, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        print(json.dumps(command, ensure_ascii=False, indent=2))
        return 0

    except KeyboardInterrupt:
        print("Recording cancelled by user.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"No command JSON was issued: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
