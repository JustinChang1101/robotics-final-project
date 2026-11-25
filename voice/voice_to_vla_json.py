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
from openai import OpenAI


TRANSCRIPTION_MODEL = "gpt-4o-mini-transcribe"
PARSER_MODEL = "gpt-4o-mini"
SAMPLE_RATE_HZ = 48000

ITEM_CLARIFICATION = (
    "請提供顆粒狀的物品，例如紅豆、綠豆、巧克力球或棉花糖。"
)
AMOUNT_CLARIFICATION = (
    "請提供合理的填充份量，例如一分滿、半滿、八分滿或全滿"
    "（範圍為 0.1 至 1.0）。"
)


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
            "status",
            "item",
            "item_is_granular",
            "amount",
            "amount_ratio",
            "clarification",
        ],
    }


SYSTEM_PROMPT = """
You are an item-and-fill-level extraction assistant for a robot.

The user may speak in Traditional Chinese or English.
Extract the requested item and the requested container fill level.
Do not issue or infer any robot action.

==================================================
0. STRICT LANGUAGE MATCHING RULE (HIGHEST PRIORITY)
==================================================

Detect the primary language of the user's transcript (English or Traditional Chinese).
- If the transcript is in English:
  `item`, `amount`, and `clarification` MUST be written in English ONLY. Do NOT translate English items into Chinese.
- If the transcript is in Traditional Chinese:
  `item`, `amount`, and `clarification` MUST be written in Traditional Chinese ONLY.

==================================================
1. ITEM VALIDATION
==================================================

Only accept small, solid, granular items that consist of individual
small pieces and can reasonably be poured or placed into a container
as loose pieces.

Examples of valid items:
- English: red beans, mung beans, soybeans, rice grains, corn kernels, chocolate beans, small chocolate balls, small candies, small marshmallows
- Traditional Chinese: 紅豆, 綠豆, 黃豆, 米粒, 玉米粒, 巧克力豆, 巧克力球, 小顆粒糖果, 小顆粒棉花糖

The examples are not an exhaustive list. You may accept another item
only if it clearly satisfies the definition above.

Reject items that are:
- Whole eggs or whole fruits
- Chicken, meat, or large food pieces
- Bread, biscuits, or other large solid objects
- Liquids
- Powders or pastes
- Not clearly granular or not suitable for loose filling

Do not treat an item as granular merely because the user gives it a
count, weight, or volume.

Set item_is_granular=true and provide a concise item name (in the same language as the transcript) only when the item clearly satisfies the granular-item definition.
Otherwise set item_is_granular=false and item=null.

==================================================
2. AMOUNT / FILL-LEVEL VALIDATION
==================================================

The amount must describe how full the container should be, or map to one of the standard portion sizes (small, medium, large).

The only valid ratios are:
0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, and 1.0.

The ratio must be between 0.1 and 1.0 inclusive, in increments of 0.1.

Standard portion-level mappings (MUST accept these):
- Small portion: "small portion", "a small portion", "a little", "a few", "少許", "一點點", "小份" -> amount_ratio=0.3
- Medium portion: "medium portion", "a medium portion", "half full", "some", "半滿", "五分滿", "一半", "中份" -> amount_ratio=0.5
- Large portion: "large portion", "a large portion", "a lot", "八分滿", "大份", "多一點" -> amount_ratio=0.8

Traditional Chinese fill-level examples:
- 一分滿 -> amount="一分滿", amount_ratio=0.1
- 兩分滿 -> amount="兩分滿", amount_ratio=0.2
- 三分滿 -> amount="三分滿", amount_ratio=0.3
- 四分滿 -> amount="四分滿", amount_ratio=0.4
- 半滿 / 五分滿 -> amount="半滿" or "五分滿", amount_ratio=0.5
- 六分滿 -> amount="六分滿", amount_ratio=0.6
- 七分滿 -> amount="七分滿", amount_ratio=0.7
- 八分滿 -> amount="八分滿", amount_ratio=0.8
- 九分滿 -> amount="九分滿", amount_ratio=0.9
- 全滿 / 十分滿 -> amount="全滿" or "十分滿", amount_ratio=1.0

English fill-level examples:
- 10% full -> amount="10% full", amount_ratio=0.1
- 30% full -> amount="30% full", amount_ratio=0.3
- half full -> amount="half full", amount_ratio=0.5
- 80% full -> amount="80% full", amount_ratio=0.8
- completely full -> amount="completely full", amount_ratio=1.0

You may accept an unambiguous equivalent expression only if it maps
exactly to one of the valid ratios above.

Reject:
- Ratios greater than 1.0 or smaller than 0.1
- Fractions that do not map to a valid ratio, such as five thirds
- Counts, such as five pieces or five eggs
- Weight or volume amounts, such as 100 grams or two tablespoons
- Completely unspecified amounts such as "適量" or "whatever"
- Any amount that does not clearly describe container fill level or portion size

Do not guess, round, or silently correct an invalid amount.
If the amount is invalid or missing, set amount=null and amount_ratio=null.

For a valid amount:
- Preserve the user's original concise expression in `amount` (in the same language as the transcript).
- Convert it to a JSON number in `amount_ratio`.
- Do not put units or extra explanations in either field.

==================================================
3. OUTPUT STATUS & BILINGUAL CLARIFICATION
==================================================

Return status="extracted" only when BOTH are valid:
- item_is_granular=true and item is a non-empty string
- amount is a valid expression and amount_ratio is valid

Otherwise return status="needs_clarification".

Keep a valid item if only the amount is invalid.
Keep a valid amount and its ratio if only the item is invalid.
Set invalid fields to null.

Generate `clarification` strictly matching the user's transcript language:

- If the transcript is in Traditional Chinese:
  - Item invalid: "請提供顆粒狀的物品，例如紅豆、綠豆、巧克力豆或棉花糖。"
  - Amount invalid: "請提供合理的份量，例如小份、半滿、八分滿或全滿（範圍為 0.1 至 1.0）。"
  - Both invalid: "請提供顆粒狀的物品（例如紅豆或巧克力豆）以及合理的份量（例如小份、半滿或八分滿）。"

- If the transcript is in English:
  - Item invalid: "Please specify a granular item, such as red beans, mung beans, chocolate beans, or small marshmallows."
  - Amount invalid: "Please specify a valid portion or fill level, such as a small portion, half full, 80% full, or completely full."
  - Both invalid: "Please specify a granular item (such as chocolate beans or red beans) and a valid portion (such as a small portion or half full)."

Never invent an item or amount. Never treat an invalid request as extracted.
"""


def validate_fill_ratio(value: Any) -> float | None:
    """Return a normalized float only for ratios 0.1..1.0 in steps of 0.1."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None

    if not math.isfinite(float(value)):
        return None

    try:
        ratio = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None

    if ratio < Decimal("0.1") or ratio > Decimal("1.0"):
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

    try:
        samples = sd.rec(
            frames,
            samplerate=SAMPLE_RATE_HZ,
            channels=1,
            dtype="int16",
            device=selected_device,
        )
        sd.wait()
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

    clarification_parts: list[str] = []
    if not valid_item:
        clarification_parts.append(ITEM_CLARIFICATION)
    if not valid_amount:
        clarification_parts.append(AMOUNT_CLARIFICATION)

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
