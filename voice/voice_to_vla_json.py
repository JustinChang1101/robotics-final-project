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
import json
import math
import os
import sys
import tempfile
import wave
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import sounddevice as sd
import numpy as np
from openai import OpenAI


TRANSCRIPTION_MODEL = "gpt-4o-mini-transcribe"
PARSER_MODEL = "gpt-4o-mini"
SAMPLE_RATE_HZ = 48000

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

WHITELISTED PORTION EXPRESSIONS (HIGHEST PRIORITY — ALWAYS ACCEPT THESE):
These whitelisted expressions override any rule against vague amounts and MUST map to the exact ratios below:
- Small (0.3): "small", "small portion", "a small portion", "a little", "a few", "少許", "一點點", "小份", "三分滿" -> amount_ratio=0.3
- Medium (0.5): "medium", "medium portion", "a medium portion", "half", "half full", "some", "半滿", "五分滿", "一半", "中份" -> amount_ratio=0.5
- Large / Max (0.8): "large", "large portion", "a large portion", "a lot", "八分滿", "大份", "多一點" -> amount_ratio=0.8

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


def record_wav(destination: Path, seconds: float, device: str | None) -> None:
    """Capture mono 16 kHz PCM from the selected/default input device."""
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

    with wave.open(str(destination), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)  # int16
        wav_file.setframerate(SAMPLE_RATE_HZ)
        wav_file.writeframes(samples.tobytes())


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
        raise RuntimeError(
            "The transcription was empty; please repeat the command."
        )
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
    valid_amount = (
        amount_ratio is not None
        and isinstance(raw_amount, str)
        and bool(raw_amount.strip())
    )
    amount = raw_amount.strip() if valid_amount else None

    if valid_item and valid_amount:
        return {
            "status": "extracted",
            "item": item,
            "amount": amount,
            "amount_ratio": amount_ratio,
            "clarification": "",
        }

    is_en = parsed.get("language") == "en"
    item_msg = ITEM_CLARIFICATION_EN if is_en else ITEM_CLARIFICATION_ZH
    amount_msg = AMOUNT_CLARIFICATION_EN if is_en else AMOUNT_CLARIFICATION_ZH

    clarification_parts: list[str] = []
    if not valid_item:
        clarification_parts.append(item_msg)
    if not valid_amount:
        clarification_parts.append(amount_msg)

    return {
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
        "--seconds",
        type=float,
        default=5.0,
        help="Microphone recording duration (default: 5).",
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
                record_wav(audio_path, args.seconds, args.device)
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

    except Exception as exc:
        print(f"No command JSON was issued: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
