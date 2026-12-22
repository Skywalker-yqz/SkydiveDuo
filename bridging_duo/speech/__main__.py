"""Recognize speech, synthesize acoustic codes, or inspect duplex playback decisions."""

import argparse
import wave
from pathlib import Path

import numpy as np
import torch

from .. import model_name
from ..cli import (
    InputError,
    Parser,
    add_recognizer,
    add_runtime,
    positive_int,
    require_dir,
    require_file,
    run_cli,
    write_json,
)
from ..frontend import AuT15B, read_wav16k
from . import AudioMoT, Duo, Session, Slot, StreamingEncoder

_DIRECTIONS = {
    "none": (True, True),
    "l1-l2": (False, True),
    "l2-l1": (True, False),
    "both": (False, False),
}
_MODES = ("auto", "listen", "think", "tool_call", "await_tool", "barge_in")


def _token_id(value):
    try:
        number = int(value)
    except ValueError:
        number = -1
    if not 0 <= number < 248320:
        raise argparse.ArgumentTypeError("Expected a language ID in 0..248319")
    return number


def _parser():
    root = Parser(prog="bridging-duo speech", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)

    def command(name, description, checkpoint):
        p = commands.add_parser(name, help=description, description=description)
        p.add_argument(
            "checkpoint", type=Path, help=f"Local {model_name(checkpoint)} directory"
        )
        add_runtime(p, parent=name != "encoder", output=True)
        if name == "encoder":
            # Keep accepting an unused --parent from older smoke-test scripts.
            p.add_argument("--parent", type=Path, help=argparse.SUPPRESS)
            return p
        p.add_argument(
            "--cache-parent",
            action="store_true",
            help="Keep language layers on device after first use",
        )
        if checkpoint == "audio-mot":
            p.add_argument(
                "--bits",
                type=int,
                choices=(2, 8),
                default=2,
                help="Precision profile for both streams",
            )
        else:
            p.add_argument(
                "--language-bits",
                type=int,
                choices=(2, 8),
                default=2,
                help="Language precision profile",
            )
            p.add_argument(
                "--speech-bits",
                type=int,
                choices=(2, 8),
                default=8,
                help="Speech precision profile",
            )
        return p

    asr = command(
        "asr", "Transcribe a WAV or 80 ms AuT features with Audio MoT", "audio-mot"
    )
    add_recognizer(asr)
    acoustic = asr.add_mutually_exclusive_group(required=True)
    acoustic.add_argument(
        "--wav",
        type=Path,
        metavar="FILE",
        help="Mono 16 kHz PCM16 WAV, requires --recognizer or DUO_RECOGNIZER",
    )
    acoustic.add_argument(
        "--features",
        type=Path,
        metavar="FILE",
        help="Local [T,2048] float .npy with one Audio MoT frame per 80 ms, bypassing DUO_RECOGNIZER",
    )
    asr.add_argument(
        "--max-tokens",
        type=positive_int,
        default=128,
        help="Maximum generated language tokens",
    )
    asr.add_argument(
        "--stop-ids",
        type=_token_id,
        nargs="+",
        default=(248044, 248046),
        metavar="ID",
        help="Stop on any listed token, excluding it from output",
    )
    asr.add_argument(
        "--prompt-ids",
        type=_token_id,
        nargs="+",
        default=(),
        metavar="ID",
        help="Optional language prefix before audio",
    )
    tts = command(
        "tts", "Generate paired acoustic codes from text or token IDs", "audio-mot"
    )
    for p in (asr, tts):
        p.add_argument(
            "--tokenizer",
            type=Path,
            metavar="FILE",
            help="Local tokenizer.json, otherwise look in the language directory",
        )
    source = tts.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Text to synthesize")
    source.add_argument(
        "--text-file", type=Path, metavar="FILE", help="UTF-8 text file"
    )
    source.add_argument(
        "--token-ids",
        type=_token_id,
        nargs="+",
        metavar="ID",
        help="Pre-tokenized language input",
    )
    tts.add_argument(
        "--cam", type=Path, metavar="FILE", help="Optional 192-value CAM++ .npy vector"
    )
    tts.add_argument(
        "--max-ticks", type=positive_int, default=80, help="Maximum 80 ms ticks"
    )
    tts.add_argument(
        "--min-ticks",
        type=int,
        help="Ignore the stop control for this many ticks (default: min(3, max-ticks))",
    )

    probe = command(
        "probe",
        "Inspect duplex gate and DuoCodec codes with neutral text streams",
        "duplex",
    )
    probe.add_argument(
        "--wav",
        type=Path,
        required=True,
        metavar="FILE",
        help="Mono 16 kHz PCM16 WAV",
    )
    probe.add_argument(
        "--max-ticks",
        type=positive_int,
        help="Limit 120 ms ticks, otherwise process the full file",
    )
    probe.add_argument(
        "--mode",
        choices=_MODES,
        default="auto",
        help="Only auto permits playback, other modes still advance history",
    )
    probe.add_argument(
        "--cut",
        choices=tuple(_DIRECTIONS),
        default="none",
        help="Disable a language link, e.g. l1-l2 removes L1 to L2",
    )
    command("encoder", "Check the duplex encoder on 120 ms of silence", "duplex")
    command("audio-mot", "Check the two-stream model on synthetic input", "audio-mot")
    command("duplex", "Check the four-stream model on synthetic input", "duplex")
    return root


def _tokenizer(args, *, required):
    path = args.tokenizer or args.parent / "tokenizer.json"
    if not required and not args.tokenizer and not path.exists():
        return None
    require_file(path, "--tokenizer or tokenizer.json under --parent")
    from tokenizers import Tokenizer

    try:
        return Tokenizer.from_file(str(path))
    except Exception as exc:
        raise InputError("Expected a valid local tokenizer.json") from exc


def _text_ids(args):
    if args.token_ids is not None:
        if args.tokenizer:
            raise InputError("--tokenizer cannot be used with --token-ids")
        return args.token_ids
    text = args.text
    if args.text_file is not None:
        path = require_file(args.text_file, "--text-file")
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise InputError("Expected a readable UTF-8 text file") from exc
    if not text.strip():
        raise InputError("Text must contain at least one non-whitespace character")
    ids = _tokenizer(args, required=True).encode(text, add_special_tokens=False).ids
    if not ids or any(i >= 248320 for i in ids):
        raise InputError("Expected a nonempty sequence of language IDs in 0..248319")
    return ids


def _voice(path):
    if path is None:
        return None
    path = require_file(path, "--cam")
    message = "Expected a CAM++ .npy vector with 192 finite real values"
    try:
        with path.open("rb") as stream:
            values = np.lib.format.read_array(stream, allow_pickle=False)
    except (OSError, ValueError, EOFError) as exc:
        raise InputError(message) from exc
    if values.shape != (192,) or values.dtype.kind not in "fiu":
        raise InputError(message)
    with np.errstate(over="ignore"):
        values = values.astype(np.float32)
    if not np.isfinite(values).all():
        raise InputError(message)
    return torch.from_numpy(values)


def _model(args):
    if args.command in ("tts", "asr", "audio-mot"):
        model = AudioMoT(
            args.checkpoint, args.parent, device=args.device, bits=args.bits
        )
    else:
        model = Duo(
            args.checkpoint,
            args.parent,
            device=args.device,
            language_bits=args.language_bits,
            speech_bits=args.speech_bits,
        )
    return model.cache_parent() if args.cache_parent else model


def _saved_features(path, device):
    """Load pre-adapter AuT frames in the same FP32 format as the WAV frontend."""
    path = require_file(path, "--features")
    if path.suffix.lower() != ".npy":
        raise InputError("--features requires a NumPy .npy file")
    try:
        with path.open("rb") as stream:
            frames = np.lib.format.read_array(stream, allow_pickle=False)
    except (OSError, ValueError, TypeError, EOFError, OverflowError):
        raise InputError(
            "Expected a readable .npy array without pickled objects"
        ) from None
    if frames.ndim != 2 or frames.shape[0] == 0 or frames.shape[1] != 2048:
        raise InputError("--features requires shape [T,2048] with at least one frame")
    if frames.dtype.kind != "f":
        raise InputError("--features requires real floating-point values")
    with np.errstate(over="ignore", invalid="ignore"):
        frames = np.ascontiguousarray(frames, dtype=np.float32)
    if not np.isfinite(frames).all():
        raise InputError("--features values must remain finite in FP32")
    return torch.from_numpy(frames).to(device)


def _wav_features(args):
    path = require_file(args.wav, "--wav")
    try:
        samples = read_wav16k(path)
    except (wave.Error, EOFError, ValueError, OSError) as exc:
        raise InputError("Expected a complete mono 16 kHz PCM16 WAV") from exc
    if len(samples) < 1280:
        raise InputError("Audio MoT needs at least 80 ms of input")
    recognizer = require_dir(args.recognizer, "--recognizer or DUO_RECOGNIZER")
    if not (recognizer / "model.safetensors").is_file():
        require_file(recognizer / "model.safetensors.index.json", "15B model index")
    return AuT15B.from_pretrained(recognizer, mode="audio-mot", device=args.device)(
        samples
    )


def _asr(args):
    tok = _tokenizer(args, required=False)
    features = (
        _saved_features(args.features, args.device)
        if args.features is not None
        else _wav_features(args)
    )
    ids = _model(args).recognize(
        features,
        max_tokens=args.max_tokens,
        prompt_ids=args.prompt_ids,
        stop_ids=args.stop_ids,
    )
    return {"token_ids": ids, "text": tok.decode(ids) if tok is not None else None}


def _tts(args):
    minimum = min(3, args.max_ticks) if args.min_ticks is None else args.min_ticks
    if not 0 <= minimum <= args.max_ticks:
        raise InputError("--min-ticks must be between 0 and --max-ticks")
    ids = _text_ids(args)
    cam = _voice(args.cam)
    codes = _model(args).synthesize(
        ids, cam=cam, max_ticks=args.max_ticks, min_ticks=minimum
    )
    return {"codec": "acoustic-25hz", "tick_ms": 80, "codes": codes}


def _probe(args):
    path = require_file(args.wav, "--wav")
    try:
        stream = wave.open(str(path), "rb")
    except (wave.Error, EOFError, OSError) as exc:
        raise InputError("Expected a readable WAV file") from exc
    with stream:
        if (stream.getnchannels(), stream.getframerate(), stream.getsampwidth()) != (
            1,
            16000,
            2,
        ):
            raise InputError("Expected a mono 16 kHz PCM16 WAV")
        full, tail = divmod(stream.getnframes(), 1920)
        total = full + int(tail >= 640)
        if not total:
            raise InputError("The duplex encoder needs at least 40 ms of input")
        ticks = []
        encoder = StreamingEncoder(args.checkpoint, device=args.device)
        model = _model(args)
        session = Session()
        for i in range(min(total, args.max_ticks or total)):
            count = 1920 if i < full else tail
            data = stream.readframes(count)
            if len(data) != 2 * count:
                raise InputError("Incomplete WAV file")
            samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768
            frames = encoder.push(samples)
            if count < 1920:
                frames = encoder.finish()
            out, session = model.tick(
                frames[0], session, mode=args.mode, directions=_DIRECTIONS[args.cut]
            )
            ticks.append(
                {
                    "start_ms": 120 * i,
                    "probability": out["probability"],
                    "active": session.active,
                    "codes": out["codes"],
                }
            )
    return {
        "codec": "DuoCodec",
        "tick_ms": 120,
        "mode": args.mode,
        "cut": args.cut,
        "truncated": len(ticks) < total,
        "ticks": ticks,
    }


def _check(args):
    if args.command == "audio-mot":
        model = _model(args)
        parts = [model.embed("ctrl", [13, 7]), model.embed("aut", torch.zeros(1, 2048))]
        out, state = model.forward(parts)
        first = out["acoustic"][0, -1].argmax()
        tensors = {
            "first": out["acoustic"],
            "second": model.second_logits(out["context"][0, -1], first),
        }
    else:
        encoder = StreamingEncoder(args.checkpoint, device=args.device)
        frames = encoder.push(torch.zeros(1920))
        if args.command == "encoder":
            if frames.shape != (1, 2048) or not torch.isfinite(frames).all():
                raise RuntimeError("Invalid encoder result")
            return {"tick_ms": 120, "frames": list(frames.shape)}
        model = _model(args)
        slots = [Slot(frame=frames[0], control=1)] + [Slot(control=1)] * 4
        out, state = model.forward(slots)
        tensors = {
            "codes": out["audio"],
            "gate": out["outspoken"],
            "reply": out["l2_control"],
        }
    if len(state) != 64 or any(not torch.isfinite(t).all() for t in tensors.values()):
        raise RuntimeError("Invalid output or incomplete cache")
    return {
        "layers": len(state),
        "shapes": {k: list(v.shape) for k, v in tensors.items()},
    }


def _check_layout(args):
    root = require_dir(args.checkpoint, "checkpoint")
    if args.command in ("encoder", "probe", "duplex"):
        for name in (
            "aut_8p33hz.safetensors",
            "aut_8p33hz_config.json",
            "mel_filters.npy",
        ):
            require_file(root / name, "duplex " + name)
        if args.command == "encoder":
            return
        stem = "four_tower_layer"
    else:
        require_file(root / "audio_mtp_head.safetensors", "Audio MoT prediction head")
        stem = "s_layer"
    require_file(root / "interfaces.safetensors", "Speech interfaces")
    for i in range(64):
        require_file(root / f"{stem}_{i:02d}.safetensors", f"Speech layer {i}")
    parent = require_dir(args.parent, "--parent or DUO_LANGUAGE")
    if (parent / "embed_norm_head.safetensors").is_file():
        for i in range(64):
            require_file(parent / f"layer_{i:02d}.safetensors", f"quantized layer {i}")
    else:
        require_file(
            parent / "model.safetensors.index.json",
            "27B language index or quantized export",
        )


@torch.no_grad()
def main(argv=None):
    args = _parser().parse_args(argv)
    _check_layout(args)
    action = {"asr": _asr, "tts": _tts, "probe": _probe}.get(args.command, _check)
    write_json({"command": args.command, **action(args)}, args.output)


if __name__ == "__main__":
    run_cli(main)
