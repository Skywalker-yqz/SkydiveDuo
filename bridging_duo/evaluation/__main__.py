"""Validate local JSONL input or evaluate DuoCodec codes. Report aggregate metrics only."""

from pathlib import Path
import math
import sys

import torch

from .metrics import AudioMetrics
from ..cli import (
    InputError,
    Parser,
    add_editx,
    check_editx,
    positive_int,
    require_dir,
    require_file,
    run_cli,
    write_json,
)
from ..editx.inputs import check_codes, check_history, check_wav, decode_json
from ..editx.voice import Voice
from ..editx.dialogue import plan, wave_features
from ..editx.hearing import Listener

PROMPT = ("reference", "text", "include_text", "instruction", "system")
FIELDS = {"codes", "prefix_length", "text_nats", "history", "wav", *PROMPT}


def parse_row(row, joint=False):
    if not isinstance(row, dict) or "codes" not in row:
        raise InputError("Expected a JSON object with codes")
    if set(row) - FIELDS:
        raise InputError("Unexpected field. See the evaluation input format.")
    codes = check_codes(row["codes"])
    prefix = row.get("prefix_length", 0)
    if type(prefix) is not int or not 0 <= prefix < len(codes):
        raise InputError("prefix_length must leave a nonempty suffix")
    if not joint and {"text_nats", "wav", "history"}.intersection(row):
        raise InputError("Use --joint to include plan scores")
    for key in ("text", "instruction", "system", "wav"):
        if key in row and not isinstance(row[key], str):
            raise InputError(f"Expected a string for {key}")
    if not isinstance(row.get("include_text", True), bool):
        raise InputError("Expected a boolean include_text")
    if joint and (
        prefix
        or not row.get("text", "").strip()
        or ("text_nats" in row) == ("wav" in row)
    ):
        raise InputError(
            "Joint scoring requires a complete reply, text and exactly one of wav or text_nats"
        )
    if "history" in row:
        if "wav" not in row:
            raise InputError("History requires a user WAV")
        check_history(row["history"])
    if "reference" in row:
        check_codes(row["reference"], reference=True)
    if "text_nats" in row:
        nats = row["text_nats"]
        if type(nats) not in (int, float) or not 0 <= nats < math.inf:
            raise InputError("Expected a finite nonnegative plan NLL")
    return codes, prefix, {key: row[key] for key in PROMPT if key in row}


def local_wav(root, value):
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts or "\0" in value:
        raise InputError("Use a relative WAV path within the audio directory")
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root):
        raise InputError("WAV resolves outside the audio directory")
    return check_wav(resolved)


def records(source, root, joint):
    with source.open("rb") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = decode_json(line.decode("utf-8"))
                codes, start, prompt = parse_row(row, joint)
                if "wav" in row:
                    row["wav"] = local_wav(root, row["wav"])
            except InputError as exc:
                raise InputError(f"Line {i}. {exc}") from None
            except (OSError, RuntimeError, UnicodeError, ValueError):
                raise InputError(
                    f"Line {i}. Check UTF-8 encoding and the local WAV path."
                ) from None
            yield i, row, codes, start, prompt


def validate(source, root, joint):
    items = tokens = waves = 0
    for _, row, codes, start, _ in records(source, root, joint):
        items += 1
        tokens += len(codes) - start
        waves += int("wav" in row)
    if not items:
        raise InputError("Provide at least one nonempty JSONL record")
    return {"items": items, "tokens": tokens, "wav_items": waves, "joint": joint}


@torch.inference_mode()
def main(argv=None):
    p = Parser(
        prog="bridging-duo evaluate",
        description=__doc__,
        epilog="Validate without weights using bridging-duo evaluate INPUT --validate-only.",
    )
    p.add_argument(
        "checkpoint",
        nargs="?",
        type=Path,
        help="Bridging DUO-EditX directory, optional with --validate-only",
    )
    p.add_argument("input", type=Path, help="UTF-8 JSONL with one utterance per line")
    add_editx(p)
    p.add_argument(
        "--full", action="store_true", help="Also normalize over the full vocabulary"
    )
    p.add_argument(
        "--joint",
        action="store_true",
        help="Score reference plans and complete replies",
    )
    p.add_argument(
        "--wav-root",
        type=Path,
        metavar="DIR",
        help="Resolve WAV names under this directory (default: beside the JSONL file)",
    )
    p.add_argument(
        "--max-tokens",
        type=positive_int,
        help="Joint WAV plan limit including end marker (default: 160)",
    )
    p.add_argument(
        "--validate-only",
        action="store_true",
        help="Check all records and print counts without loading any model",
    )
    argv = sys.argv[1:] if argv is None else argv
    args = p.parse_args(argv)
    if not args.joint and (
        args.wav_root
        or args.max_tokens
        or any(v == "--recognizer" or v.startswith("--recognizer=") for v in argv)
    ):
        p.error("--recognizer, --wav-root and --max-tokens require --joint")
    if not args.validate_only and not args.checkpoint:
        p.error("provide the Bridging DUO-EditX directory or use --validate-only")
    source = require_file(args.input, "input")
    root = require_dir(args.wav_root or source.parent, "--wav-root").resolve()
    counts = validate(source, root, args.joint)
    if args.validate_only:
        write_json(counts, args.output)
        return
    check_editx(args, listen=bool(counts["wav_items"]))
    voice = Voice(args.checkpoint, args.parent, args.editx, args.device)
    if args.resident:
        voice.parent.preload(expand_quantized=True)
    stats = AudioMetrics()
    text_sum = 0.0
    listener = None
    for i, row, codes, start, prompt in records(source, root, args.joint):
        try:
            if "wav" in row:
                if listener is None:
                    listener = Listener(args.checkpoint, args.parent, args.device)
                    listener.parent = voice.parent
                features = wave_features(row["wav"], args.recognizer, args.device)
                result = plan(
                    listener,
                    voice.tok,
                    features,
                    history=row.get("history", ()),
                    target=row["text"],
                    max_tokens=args.max_tokens or 160,
                )
                del features
                text_sum += result["text_nats"]
            elif args.joint:
                text_sum += float(row["text_nats"])
            z = voice.score(codes, full=args.full, **prompt)
            stats.add(z[start:], codes[start:], start)
        except (TypeError, KeyError, ValueError, OverflowError):
            raise InputError(
                f"Line {i}. Check the reference, prompt length, token budget and checkpoint compatibility."
            ) from None
    summary = stats.summary(text_sum if args.joint else None)
    if args.joint:
        summary["text_nats"] = text_sum
    write_json(summary, args.output)


if __name__ == "__main__":
    run_cli(main)
