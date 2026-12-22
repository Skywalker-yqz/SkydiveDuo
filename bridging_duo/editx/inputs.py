"""Local input formats shared by the dialogue and evaluation commands."""

import json
from pathlib import Path
import wave

from ..cli import InputError, require_file
from ..evaluation.metrics import validate_codes


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise InputError("Duplicate JSON keys")
    return obj


def decode_json(text):
    try:
        return json.loads(text, object_pairs_hook=_object)
    except (ValueError, RecursionError):
        raise InputError("Expected valid JSON with unique keys") from None


def read_json(path, label):
    return decode_json(require_file(path, label).read_text(encoding="utf-8"))


def check_codes(codes, *, reference=False):
    if not isinstance(codes, list):
        raise InputError("Provide a JSON array of DuoCodec IDs")
    if reference and len(codes) < 25:
        raise InputError("The reference must contain at least 25 codes")
    if not reference and len(codes) > 960:
        raise InputError("Use at most 960 target codes per record")
    try:
        validate_codes(codes)
    except ValueError as exc:
        raise InputError(str(exc)) from None
    return codes


def check_history(history):
    if not isinstance(history, list) or any(
        not isinstance(pair, list)
        or len(pair) != 2
        or not all(isinstance(s, str) for s in pair)
        for pair in history
    ):
        raise InputError("Expected a JSON list of [user, assistant] string pairs")
    return history


def check_wav(path):
    try:
        with wave.open(str(require_file(path, "WAV input")), "rb") as f:
            if (f.getnchannels(), f.getframerate(), f.getsampwidth()) != (
                1,
                16000,
                2,
            ) or f.getnframes() < 160:
                raise InputError(
                    "Expected a mono 16 kHz PCM16 WAV with at least 10 ms of audio"
                )
            f.setpos(f.getnframes() - 1)
            if len(f.readframes(1)) != 2:
                raise InputError("Incomplete WAV input")
    except (EOFError, wave.Error, OSError):
        raise InputError("Expected a readable WAV input") from None
    return Path(path)
