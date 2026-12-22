"""Check the integrity and model layout of a local Bridging DUO release."""

from hashlib import sha256
import json
from pathlib import Path

from safetensors import safe_open

from . import model_name
from .cli import (
    InputError,
    Parser,
    add_output,
    require_dir,
    require_file,
    run_cli,
    write_json,
)


PROFILES = {
    model_name("duplex"): (66, 3513, 3965182232),
    model_name("audio-mot"): (67, 2665, 3111890049),
    model_name("duo-editx"): (1, 2035, 2900480210),
}


# Pin the checked manifests independently of the model directory.
MANIFEST_SHA256 = {
    model_name(
        "duplex"
    ): "1f2f9ef6695d497b90f2a8aa6f6d2ae741d378b4e8f394d8c588a9b05c8537b3",
    model_name(
        "audio-mot"
    ): "e1c0540fd28549266e6caa103844118c10d43ae4763e063a65033548550ce0cb",
    model_name(
        "duo-editx"
    ): "bc612f923b44733426d016fda85a34e1417d5a51a5c02d30393b29e367ab11cb",
}


def digest(path):
    h = sha256()
    with path.open("rb") as src:
        while block := src.read(8 << 20):
            h.update(block)
    return h.hexdigest()


def verify(root, variant, checksum=True, *, strict=False):
    variant = model_name(variant)
    if variant not in PROFILES:
        raise InputError("Unknown model profile")
    directory = require_dir(Path(root) / variant, variant)
    manifest = require_file(directory / "SHA256SUMS", variant + " SHA256SUMS")
    if directory.is_symlink() or manifest.is_symlink():
        raise InputError(f"Expected a regular directory and manifest for {variant}")
    raw = manifest.read_bytes()
    if sha256(raw).hexdigest() != MANIFEST_SHA256[variant]:
        raise InputError(
            f"Unrecognized {variant} manifest. Check model and code versions."
        )
    files = {}
    for row in raw.decode("ascii").splitlines():
        expected, name = row.split(maxsplit=1)
        files[name] = expected
    entries = list(directory.iterdir())
    names = {p.name for p in entries}
    extras = names - set(files) - {"SHA256SUMS", "README.md"}
    if strict and (extras or any(p.is_symlink() or not p.is_file() for p in entries)):
        raise InputError(f"Unexpected file, directory or link in {variant}")
    if any(Path(name).suffix in (".json", ".safetensors", ".npy") for name in extras):
        raise InputError(f"Unexpected model asset in {variant}")
    shards = tensors = count = total = 0
    for name, expected in files.items():
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise InputError(f"Expected a regular file at {name}")
        total += path.stat().st_size
        if path.suffix in (".safetensors", ".npy") and path.stat().st_size < 512:
            raise InputError(
                f"Missing or incomplete {name}. Fetch the full Git LFS files."
            )
        if checksum and digest(path) != expected:
            raise InputError(f"Checksum mismatch in {name}")
        if path.suffix == ".safetensors":
            shards += 1
            with safe_open(path, framework="numpy") as src:
                if src.metadata():
                    raise InputError(f"Unexpected metadata in {name}")
                for k in src.keys():
                    view = src.get_slice(k)
                    if view.get_dtype() not in ("BF16", "F32"):
                        raise InputError(f"Unexpected dtype in {name}")
                    size = 1
                    for v in view.get_shape():
                        size *= v
                    count += size
                    tensors += 1
        elif path.suffix == ".json":
            json.loads(path.read_text(encoding="utf-8"))
        elif path.suffix == ".npy":
            import numpy as np

            a = np.load(path, allow_pickle=False)
            if (
                a.shape != (201, 128)
                or a.dtype != np.float32
                or not np.isfinite(a).all()
            ):
                raise InputError("Incompatible Mel filter bank")
    if (shards, tensors, count) != PROFILES[variant]:
        raise InputError(f"Unexpected checkpoint layout in {variant}")
    return {
        "files": len(files),
        "bytes": total,
        "shards": shards,
        "tensors": tensors,
        "values": count,
        "sha256_checked": checksum,
    }


def main(argv=None):
    p = Parser(prog="bridging-duo verify", description=__doc__)
    p.add_argument("root", type=Path, help="Companion model repository root")
    p.add_argument(
        "--variant",
        type=model_name,
        choices=list(PROFILES),
        help="Limit verification to a single model",
    )
    p.add_argument(
        "--headers-only",
        action="store_true",
        help="Skip asset digests, still check manifest identity",
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="Also reject unlisted files and links inside selected checkpoint folders",
    )
    add_output(p)
    args = p.parse_args(argv)
    selected = [args.variant] if args.variant else PROFILES
    if (
        args.output
        and args.strict
        and any(
            args.output.resolve().is_relative_to((args.root / name).resolve())
            for name in selected
        )
    ):
        p.error("Choose an output location outside the model directories")
    write_json(
        {
            key: verify(args.root, key, not args.headers_only, strict=args.strict)
            for key in selected
        },
        args.output,
    )


if __name__ == "__main__":
    run_cli(main)
