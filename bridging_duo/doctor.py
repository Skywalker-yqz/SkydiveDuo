"""Check dependencies and run a small BF16 calculation without downloading any model."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform
import sys

from . import MODEL_NAMES, model_name
from .cli import InputError, Parser, add_runtime, require_dir, run_cli, write_json


def runtime(device):
    packages = {}
    for name in ("torch", "numpy", "safetensors", "tokenizers", "sentencepiece"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            raise InputError(
                f"Missing {name}. Install the project dependencies."
            ) from None
    import torch
    from torch.nn.functional import scaled_dot_product_attention

    try:
        x = torch.ones((1, 1, 4, 64), dtype=torch.bfloat16, device=device)
        y = scaled_dot_product_attention(x, x, x, is_causal=True)
        ok = torch.allclose(x, y, atol=0.01)
    except RuntimeError:
        ok = False
    if not ok:
        raise InputError(
            "BF16 attention failed. Check the PyTorch build and selected device."
        )
    return {
        "python": platform.python_version(),
        "system": sys.platform,
        "machine": platform.machine(),
        "packages": packages,
        "device": device,
        "bf16_attention": True,
    }


def main(argv=None):
    p = Parser(prog="bridging-duo doctor", description=__doc__)
    add_runtime(p, output=True)
    p.add_argument(
        "--model-root", type=Path, help="Also check the companion model headers"
    )
    p.add_argument(
        "--variant",
        type=model_name,
        choices=list(MODEL_NAMES.values()),
        help="Check only this model under --model-root",
    )
    args = p.parse_args(argv)
    if args.variant and not args.model_root:
        p.error("--variant requires --model-root")
    result = runtime(args.device)
    if args.model_root:
        from .verify import PROFILES, verify

        root = require_dir(args.model_root, "--model-root")
        result["checkpoints"] = {
            name: verify(root, name, checksum=False)
            for name in ([args.variant] if args.variant else PROFILES)
        }
    write_json(result, args.output)


if __name__ == "__main__":
    run_cli(main)
