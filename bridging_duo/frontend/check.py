"""Check Mel filters and frame selection, then optionally test frozen audio encoders."""

import math
from pathlib import Path

import torch

from ..cli import (
    InputError,
    Parser,
    add_runtime,
    require_dir,
    require_file,
    run_cli,
    write_json,
)
from .aut import AuT15B, _align, _mel_filters


_MODES = ("audio-mot", "duo-editx")
_LENGTHS = (0, 159, 160, 1279, 1280, 17520, 32000)


def _check_features(tone):
    bank = _mel_filters().to(tone.device)
    if bank.shape != (201, 128) or not (bank >= 0).all():
        raise InputError("Invalid Mel filter shape or values")
    if not (bank.sum(0) > 0).all() or ((bank > 0).sum(1) > 2).any():
        raise InputError("Unexpected Mel filter coverage")
    window = torch.hann_window(400, device=tone.device)
    spectrum = torch.fft.rfft(tone.unfold(0, 400, 160) * window).abs().square()
    mel = spectrum @ bank
    if not mel.isfinite().all() or not (mel.sum(-1) > 0).all():
        raise InputError("Synthetic waveform produced invalid Mel energies")

    rows = torch.arange(117, device=tone.device)
    aligned = _align(rows, 112)
    expected = [int((i + 0.5) * 104 / 100) for i in range(100)]
    expected.extend(104 + int((i + 0.5) * 13 / 12) for i in range(12))
    if aligned.tolist() != expected or len(_align(rows[:105], 100)) != 100:
        raise InputError("Unexpected alignment of full or partial frame windows")
    return {"mel_filters": list(bank.shape), "aligned_frames": len(aligned)}


def _check_encoder(directory, mode, tone):
    model = AuT15B.from_pretrained(directory, mode=mode, device=str(tone.device))
    if any(p.requires_grad for p in model.parameters()):
        raise InputError(f"{mode} encoder weights must be frozen")
    frames = []
    for size in _LENGTHS:
        result = model(tone[:size])
        expected = size // 1280
        if mode == "duo-editx" and size >= 160:
            expected = max(expected, 1)
        if result.shape != (expected, 2048) or not result.isfinite().all():
            raise InputError(f"Invalid {mode} output for {size} input samples")
        if result.requires_grad or (expected and not result.count_nonzero()):
            raise InputError(f"Unexpected gradients or empty features in {mode}")
        frames.append(len(result))

    # At a fixed total length, future audio outside the warmup cannot change early rows.
    changed = tone.clone()
    changed[24000:] = 0
    if not torch.allclose(model(changed)[:10], result[:10], rtol=1e-5, atol=1e-6):
        raise InputError(f"Future audio changed the early {mode} features")
    return {"tensors": len(model.state_dict()), "frames": frames}


def check(directory=None, *, device="cpu", mode=None):
    """Return a JSON-compatible report. Only an explicit directory loads weights."""
    if mode is not None and (mode not in _MODES or directory is None):
        raise InputError("Select a supported --mode and provide a local 15B directory")
    if directory is not None:
        root = require_dir(directory, "15B checkpoint")
        if not (root / "model.safetensors").is_file():
            require_file(root / "model.safetensors.index.json", "15B model index")
    tone = 0.15 * torch.sin(
        torch.arange(32000, device=device) * (440 * math.pi / 16000)
    )
    result = {"device": str(tone.device), **_check_features(tone), "encoders": {}}
    if directory is not None:
        result["input_samples"] = list(_LENGTHS)
        for name in _MODES if mode is None else (mode,):
            result["encoders"][name] = _check_encoder(root, name, tone)
    return result


def main(argv=None):
    parser = Parser(prog="bridging-duo frontend", description=__doc__)
    location = parser.add_mutually_exclusive_group()
    location.add_argument(
        "directory", type=Path, nargs="?", help="Optional local 15B checkpoint"
    )
    location.add_argument(
        "--recognizer",
        type=Path,
        metavar="DIR",
        help="Explicit alternative to the positional checkpoint directory",
    )
    parser.add_argument(
        "--mode",
        choices=_MODES,
        help="With a checkpoint, test only this branch (otherwise both)",
    )
    add_runtime(parser, output=True)
    args = parser.parse_args(argv)
    result = check(
        args.recognizer or args.directory, device=args.device, mode=args.mode
    )
    write_json(result, args.output)


if __name__ == "__main__":
    run_cli(main)
