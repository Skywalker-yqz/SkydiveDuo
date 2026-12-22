"""Local SafeTensors indices, with explicit selection of the indexed tensors."""

from collections import defaultdict
import json
from pathlib import Path

from safetensors import SafetensorError, safe_open

from .cli import InputError


INDEX = "model.safetensors.index.json"


def _local_file(root, name):
    try:
        root = Path(root).resolve(strict=True)
        path = (root / name).resolve(strict=True)
        # Hugging Face caches link snapshots/<revision>/<file> to ../../blobs/<hash>.
        # Compare to the lexical sibling so a redirected blobs directory cannot
        # turn a different repository into an allowed target.
        in_cache = (
            root.parent.name == "snapshots"
            and path.parent == root.parent.parent / "blobs"
        )
        if (path.is_relative_to(root) or in_cache) and path.is_file():
            return path
    except (OSError, RuntimeError, ValueError):
        pass
    raise InputError("Expected a regular local model file within the selected export")


def _check_name(name):
    if (
        not isinstance(name, str)
        or not name.isprintable()
        or any(ch in name for ch in "/\\:")
        or Path(name).suffix != ".safetensors"
    ):
        raise InputError("Expected a local SafeTensors shard name")


def local_shard(root, name) -> Path:
    """Resolve one shard within an export or its own Hugging Face cache."""
    _check_name(name)
    return _local_file(root, name)


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def load_index(root) -> dict[str, str]:
    """Validate the full weight map. Only requested shards must be present."""
    index = _local_file(root, INDEX)
    try:
        data = json.loads(index.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    except (OSError, ValueError, RecursionError):
        raise InputError(
            "Expected a valid UTF-8 model index with unique keys"
        ) from None
    mapping = data.get("weight_map") if isinstance(data, dict) else None
    if not isinstance(mapping, dict) or not mapping:
        raise InputError("Expected a nonempty model weight map")
    for key, name in mapping.items():
        if not key.strip() or not key.isprintable():
            raise InputError("Expected a valid tensor name in the weight map")
        _check_name(name)
    return mapping


def read_shard(
    root, name, *, keys=None, prefixes="", exclude=(), device="cpu", dtype=None
):
    """Read exact keys from an index, or filter an unindexed file by prefix."""
    path = local_shard(root, name)
    try:
        with safe_open(path, framework="pt", device="cpu") as source:
            if keys is None:
                keys = [k for k in source.keys() if k.startswith(prefixes)]
            return {
                k: source.get_tensor(k).to(device=device, dtype=dtype)
                for k in keys
                if not k.endswith(exclude)
            }
    except (SafetensorError, OSError, KeyError):
        raise InputError("Invalid model shard or missing indexed tensor") from None


def read_indexed(root, mapping, prefixes, *, exclude=(), device="cpu", dtype=None):
    """Read each selected key only from the shard that owns it."""
    groups = defaultdict(list)
    for key, name in mapping.items():
        if key.startswith(prefixes) and not key.endswith(exclude):
            groups[name].append(key)
    if not groups:
        raise InputError("Missing required tensors in the weight map")
    result = {}
    for name, keys in groups.items():
        result.update(read_shard(root, name, keys=keys, device=device, dtype=dtype))
    return result
