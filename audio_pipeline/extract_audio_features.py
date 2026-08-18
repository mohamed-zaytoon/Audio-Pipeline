"""
extract_audio_features.py

1. Reads audio files from an input folder.
2. Sends each audio file to OpenRouter's chat completions API with a
   dedicated prompt asking the model to extract structured features.
3. Validates that the model's response is valid JSON.
4. Saves the JSON to an output folder as <original_filename>.json

Requirements:
    pip install requests

Setup:
    export OPENROUTER_API_KEY="sk-or-..."

Usage:
    python extract_audio_features.py --input ./audio_in --output ./audio_out
    python extract_audio_features.py --input ./audio_in --output ./audio_out --model google/gemini-3.7-flash
"""

import argparse
import base64
import json
import logging
import mimetypes
import os
import re
import sys
import time
from pathlib import Path

import requests

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "google/gemini-3.7-flash"

SUPPORTED_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac", ".webm"}
EXT_TO_FORMAT = {
    ".mp3": "mp3",
    ".wav": "wav",
    ".m4a": "m4a",
    ".flac": "flac",
    ".ogg": "ogg",
    ".aac": "aac",
    ".webm": "webm",
}

# This version is tailored for building/curating an Arabic ASR (speech
# recognition) dataset: speaker gender, emotion, duration, and the
# audio/linguistic metadata that matters when selecting or filtering

# -> we can change the prompt to extract different features if needed, but this is a
#    good starting point.

FEATURE_EXTRACTION_PROMPT = """\
You are an audio analysis engine supporting an Arabic Automatic Speech
Recognition (ASR) dataset pipeline. Listen to the provided audio file
carefully and extract its features. Respond with ONLY a single valid JSON
object - no markdown code fences, no commentary, no explanation before or
after it.

Use exactly this schema (use null for anything you cannot determine):

{
  "duration_seconds": <number or null>,
  "sample_rate_hz_estimate": <number or null>,

  "speaker_count": <integer or null>,
  "speakers": [
    {
      "speaker_id": "<e.g. 'speaker_1'>",
      "gender": "<male/female/unknown>",
      "age_group": "<child/young_adult/adult/elderly/unknown>",
      "estimated_emotion": "<neutral/happy/sad/angry/fearful/surprised/disgusted/calm/excited/other/unknown>",
      "emotion_confidence": "<low/medium/high>",
      "speaking_rate": "<slow/normal/fast>"
    }
  ],

  "language": {
    "primary_language": "<e.g. 'Arabic'>",
    "is_arabic": <true/false>,
    "arabic_variant": "<Modern Standard Arabic (MSA)/Egyptian/Gulf/Levantine/Maghrebi/Iraqi/Sudanese/Yemeni/Other/Unknown/null>",
    "dialect_confidence": "<low/medium/high/null>",
    "code_switching": <true/false>,
    "code_switching_languages": ["<language present alongside Arabic, if any>"],
    "diacritized_speech": <true/false/null>
  },

  "transcript_summary": "<brief non-verbatim summary of spoken content, or null>",
  "transcript_word_count_estimate": <integer or null>,

  "audio_quality": {
    "overall_quality": "<poor/fair/good/excellent>",
    "signal_to_noise_ratio": "<low/medium/high/unknown>",
    "background_noise_present": <true/false>,
    "background_noise_type": "<e.g. 'traffic', 'music', 'crosstalk', 'silence', null>",
    "clipping_or_distortion": <true/false>,
    "reverb_or_echo": <true/false>,
    "recording_environment": "<studio/indoor/outdoor/phone_call/broadcast/unknown>",
    "channel_type": "<mono/stereo/unknown>"
  },

  "asr_suitability": {
    "usable_for_training": <true/false>,
    "issues": ["<e.g. 'overlapping speakers', 'low volume', 'non-Arabic content'>"],
    "recommended_action": "<keep/review/discard/null>"
  },

  "loudness": "<quiet/moderate/loud>",
  "notable_characteristics": ["<any other notable audio features relevant to ASR data curation>"]
}

Guidance:
- "gender" and "estimated_emotion" refer to the speaker(s) actually heard, not
  inferred from names or context.
- If there are multiple speakers, include one object per speaker in "speakers"
  and set "speaker_count" accordingly. If there is exactly one speaker, still
  return an array with a single entry.
- Judge "arabic_variant" from accent, vocabulary, and pronunciation cues; if
  uncertain, use "Unknown" and set "dialect_confidence" to "low".
- Do not transcribe verbatim; "transcript_summary" should paraphrase content,
  not quote it word-for-word.

Return valid JSON only.
"""

MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 5

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_api_key() -> str:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        log.error("OPENROUTER_API_KEY environment variable is not set.")
        sys.exit(1)
    return api_key


def find_audio_files(input_dir: Path) -> list[Path]:
    if not input_dir.is_dir():
        log.error(f"Input folder does not exist: {input_dir}")
        sys.exit(1)
    files = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    return files


def encode_audio_base64(path: Path) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def extract_json(text: str) -> dict:
    """
    Try to parse model output as JSON. Falls back to stripping markdown
    code fences or extracting the first {...} block if the model added
    extra text despite instructions.
    """
    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if fence_match:
        try:
            return json.loads(fence_match.group(1))
        except json.JSONDecodeError:
            pass

    brace_match = re.search(r"\{.*\}", text, re.DOTALL)
    if brace_match:
        try:
            return json.loads(brace_match.group(0))
        except json.JSONDecodeError:
            pass

    raise ValueError("Model output could not be parsed as JSON")


def call_openrouter(
    api_key: str,
    model: str,
    audio_path: Path,
) -> str:
    ext = audio_path.suffix.lower()
    audio_format = EXT_TO_FORMAT.get(ext)
    if not audio_format:
        raise ValueError(f"Unsupported audio extension: {ext}")

    audio_b64 = encode_audio_base64(audio_path)

    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": FEATURE_EXTRACTION_PROMPT},
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": audio_b64,
                            "format": audio_format,
                        },
                    },
                ],
            }
        ],
        "temperature": 0.2,
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://local-script.example",
        "X-Title": "Audio Feature Extraction Script",
    }

    resp = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=180)
    resp.raise_for_status()
    data = resp.json()

    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as e:
        raise ValueError(f"Unexpected API response shape: {data}") from e


def process_file(api_key: str, model: str, audio_path: Path, output_dir: Path) -> bool:
    log.info(f"Processing: {audio_path.name}")

    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            raw_output = call_openrouter(api_key, model, audio_path)
            parsed = extract_json(raw_output)

            out_path = output_dir / f"{audio_path.stem}.json"
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(parsed, f, indent=2, ensure_ascii=False)

            log.info(f"  -> Saved: {out_path}")
            return True

        except requests.exceptions.HTTPError as e:
            last_error = e
            log.warning(f"  Attempt {attempt}/{MAX_RETRIES} HTTP error: {e}")
        except ValueError as e:
            last_error = e
            log.warning(f"  Attempt {attempt}/{MAX_RETRIES} invalid JSON output: {e}")
        except requests.exceptions.RequestException as e:
            last_error = e
            log.warning(f"  Attempt {attempt}/{MAX_RETRIES} request failed: {e}")

        if attempt < MAX_RETRIES:
            time.sleep(RETRY_BACKOFF_SECONDS * attempt)

    log.error(f"  FAILED after {MAX_RETRIES} attempts: {audio_path.name} ({last_error})")
    return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Extract audio features via OpenRouter API.")
    parser.add_argument("--input", required=True, help="Folder containing audio files")
    parser.add_argument("--output", required=True, help="Folder to save JSON results")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"OpenRouter model (default: {DEFAULT_MODEL})")
    args = parser.parse_args()

    input_dir = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    api_key = get_api_key()
    audio_files = find_audio_files(input_dir)

    if not audio_files:
        log.warning(f"No supported audio files found in {input_dir}")
        return

    log.info(f"Found {len(audio_files)} audio file(s). Using model: {args.model}")

    succeeded, failed = 0, 0
    for audio_path in audio_files:
        ok = process_file(api_key, args.model, audio_path, output_dir)
        succeeded += ok
        failed += not ok

    log.info(f"Done. {succeeded} succeeded, {failed} failed.")


if __name__ == "__main__":
    main()
