"""Render text, continue DuoCodec, or plan a spoken reply with local checkpoints."""

from pathlib import Path
import sys

import torch

from ..cli import (
    InputError,
    Parser,
    add_editx,
    check_editx,
    positive_int,
    require_file,
    run_cli,
    write_json,
)
from .inputs import check_codes, check_history, check_wav, read_json
from .voice import Voice


def _parser():
    p = Parser(
        prog="bridging-duo editx",
        description=__doc__,
        epilog="Supply text, a WAV or a prefix. All audio IDs use local DuoCodec numbering.",
    )
    p.add_argument("checkpoint", type=Path, help="Local Bridging DUO-EditX directory")
    add_editx(p)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--text", help="Spoken text (visible in shell history)")
    source.add_argument("--text-file", type=Path, help="UTF-8 text to render")
    source.add_argument("--wav", type=Path, help="16 kHz mono PCM16 user turn")
    p.add_argument(
        "--steps",
        type=positive_int,
        default=50,
        help="Total codes including prefix, at most 960",
    )
    p.add_argument("--prefix", type=Path, help="JSON array of codes to continue")
    p.add_argument(
        "--reference", type=Path, help="JSON array of at least 25 prior voice codes"
    )
    p.add_argument("--instruction", help="Override the rendering instruction")
    p.add_argument(
        "--no-voice-text",
        action="store_true",
        help="Leave the text out of the voice prompt but keep L2 features",
    )
    listen = p.add_argument_group("WAV planning")
    listen.add_argument(
        "--history", type=Path, help="JSON array of prior [user, assistant] pairs"
    )
    listen.add_argument(
        "--max-tokens", type=positive_int, help="Plan token limit (default: 64)"
    )
    listen.add_argument(
        "--mute-l1", action="store_true", help="Disable feedback from decoded L1 text"
    )
    listen.add_argument(
        "--cut-bridge", action="store_true", help="Disable L1 to L2 links"
    )
    return p


def prepare(argv):
    p = _parser()
    args = p.parse_args(argv)
    explicit_recognizer = any(
        v == "--recognizer" or v.startswith("--recognizer=") for v in argv
    )
    if not args.wav and (
        explicit_recognizer
        or args.history
        or args.mute_l1
        or args.cut_bridge
        or args.max_tokens
    ):
        p.error("listening options require --wav")
    if args.text_file:
        args.text = (
            require_file(args.text_file, "--text-file")
            .read_text(encoding="utf-8")
            .strip()
        )
    if args.text is not None and not args.text.strip():
        p.error("text must contain a non-whitespace character")
    if not (args.text or args.wav or args.prefix):
        p.error("provide --text, --text-file, --wav or --prefix")
    args.prefix = (
        [] if not args.prefix else check_codes(read_json(args.prefix, "--prefix"))
    )
    if not len(args.prefix) < args.steps <= 960:
        p.error("--steps must exceed the prefix length and be at most 960")
    if args.reference:
        args.reference = check_codes(
            read_json(args.reference, "--reference"), reference=True
        )
    if args.wav:
        check_wav(args.wav)
    args.history = (
        check_history(read_json(args.history, "--history")) if args.history else []
    )
    check_editx(args, listen=bool(args.wav))
    return args


@torch.inference_mode()
def main(argv=None):
    args = prepare(sys.argv[1:] if argv is None else argv)
    shared = None
    result = {"text": args.text or ""}
    if args.wav:
        from tokenizers import Tokenizer
        from .hearing import Listener
        from .dialogue import plan, wave_features

        features = wave_features(args.wav, args.recognizer, args.device)
        listener = Listener(args.checkpoint, args.parent, args.device)
        if args.resident:
            shared = listener.parent.preload(expand_quantized=True)
        tok = Tokenizer.from_file(str(args.parent / "tokenizer.json"))
        result = plan(
            listener,
            tok,
            features,
            history=args.history,
            max_tokens=args.max_tokens or 64,
            mute_l1=args.mute_l1,
            cut_bridge=args.cut_bridge,
        )
        del listener, features
        if not result["text"].strip():
            write_json({**result, "codec": "DuoCodec", "codes": []}, args.output)
            return
    voice = Voice(args.checkpoint, args.parent, args.editx, args.device)
    if shared is not None:
        voice.parent = shared
    elif args.resident:
        voice.parent.preload(expand_quantized=True)
    try:
        result["codes"] = voice.generate(
            args.steps,
            args.prefix,
            text=result["text"],
            reference=args.reference,
            instruction=args.instruction,
            include_text=not args.no_voice_text,
        )
    except ValueError:
        raise InputError(
            "Check the code sequence and shorten the prompt or output budget."
        ) from None
    result["codec"] = "DuoCodec"
    write_json(result, args.output)


if __name__ == "__main__":
    run_cli(main)
