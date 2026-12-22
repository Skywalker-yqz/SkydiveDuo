"""Check a task's model and external bridge endpoints before inference."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from safetensors import safe_open, SafetensorError

from . import model_name
from .cli import (
    InputError,
    Parser,
    _location,
    add_recognizer,
    add_output,
    require_dir,
    require_file,
    run_cli,
    write_json,
)
from .shards import INDEX, load_index, local_shard
from .verify import digest, verify

# Each route depends only on the endpoints listed here.
ROUTES = {
    "encoder": ("duplex", ()),
    "duplex": ("duplex", ("language",)),
    "features": ("audio-mot", ("language",)),
    "tts": ("audio-mot", ("language",)),
    "asr": ("audio-mot", ("language", "audio")),
    "render": ("duo-editx", ("language", "voice")),
    "reply": ("duo-editx", ("language", "voice", "recognizer")),
}
QUANTIZED_SHARDS = ["embed_norm_head.safetensors"] + [
    f"layer_{i:02}.safetensors" for i in range(64)
]
VOICE = ["model-00001.safetensors"]
RECOGNIZER_SHARDS = [f"model-{i:05}-of-00008.safetensors" for i in range(1, 9)]
# SHA-256 over sorted (tensor name, dtype, shape) triples, independent of sharding.
LAYOUTS = {
    "quantized": "d75abd0bce0d6896255edf669c0f0d1de88af0b80d1691e301ee2ea4fdc982d5",
    "dense": "6fe8a8465acc9fffc501d38026514a7c7450a57425dd0887402b6f3ddfa09cef",
    "voice": "33f5853038ef6bb79d9acbf7c22af0a1a16b25bb98b91687f5db97357d34efe0",
    "audio": "10d36c9b1ccea00294c277ca2caa8c76966c1d6464d50175394cca27de777b41",
    "recognizer": "b15fad99a269b6e059b30b323cdc30a57cb0952797bfb5c976616959e46eb430",
}
# SHA-256 over the ordered sha256sum lines of the reference exports.
WEIGHTS = {
    "quantized": "8b661f7e2b5c9ec9fcb32bce32872f139b6893f6ffb4a998a29bb9665284a405",
    "recognizer": "92570c82fb053b5e4ed90ab66aa86f87183f24daf3d5b2e2ca361abfb31cb733",
    "voice": "ff550fe0a78cc07c0ee77a46e19ce201c0ea7848bb9611da3c8a3e5905986488",
}
LANGUAGE_TOKENIZER = "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"
VOICE_TOKENIZER = "25e122d9205d035033a9994c4d46a6a1b467a938654e4178fc0e5f4f5d610674"
RECOGNIZER = {
    "config.json": "4b4806ba4936f2b258f89c4fde0f09d4c9dd49ebc4de695c60b49f9704b498b4",
    "tokenizer.json": "e115caad0dde20a2d6baa523adf35ba12dc77ac56568a1a3ba90068d887bb06c",
}
RECOGNIZER_INDEX = "873bf202e4f67fafb585b5a6109f3f467388ceb038ac8672275408af87a840bb"


def _file_check(root, name, expected, label):
    if digest(require_file(root / name, label + " " + name)) != expected:
        raise InputError(f"Unexpected {label} {name}. Check the export revision.")


def _weight_check(root, names, label):
    h = sha256()
    for name in sorted(names):
        value = digest(local_shard(root, name))
        h.update(f"{value}  {name}\n".encode("ascii"))
    if h.hexdigest() != WEIGHTS[label]:
        raise InputError(f"{label} weight checksum mismatch")


def _indexed(root, kind):
    mapping = load_index(root)
    if kind == "dense":
        base = (
            "model.language_model."
            if "model.language_model.embed_tokens.weight" in mapping
            else "model."
        )
        prefixes = tuple(base + p for p in ("layers.", "embed_tokens.", "norm."))
    else:
        base = ""
        prefixes = ("thinker.audio_tower.",)
        if kind == "recognizer":
            prefixes += (
                "thinker.audio_adapter.",
                "thinker.model.layers.",
                "thinker.model.embed_tokens.",
            )
    groups = defaultdict(dict)
    for key, filename in mapping.items():
        if not key.startswith(prefixes) and not (
            kind == "dense" and key == "lm_head.weight"
        ):
            continue
        groups[filename][key] = key.removeprefix(base)
    return groups


def _schema(root, kind):
    if kind == "quantized":
        groups = dict.fromkeys(QUANTIZED_SHARDS)
    elif kind == "voice":
        groups = dict.fromkeys(VOICE)
    elif kind == "audio" and not (
        (root / INDEX).exists() or (root / INDEX).is_symlink()
    ):
        groups = {"model.safetensors": None}
    else:
        groups = _indexed(root, kind)
    rows = []
    for filename, selected in groups.items():
        path = local_shard(root, filename)
        try:
            with safe_open(path, framework="numpy") as f:
                if selected is None and kind == "audio":
                    selected = {
                        k: k for k in f.keys() if k.startswith("thinker.audio_tower.")
                    }
                if selected is None:
                    selected = {
                        k: filename + "/" + k
                        for k in f.keys()
                        if not k.endswith(".alpha_t")
                    }
                for key, label in selected.items():
                    x = f.get_slice(key)
                    rows.append((label, x.get_dtype(), x.get_shape()))
        except (SafetensorError, KeyError):
            raise InputError(
                f"Invalid {kind} shard or missing indexed tensor"
            ) from None
    encoded = json.dumps(sorted(rows), separators=(",", ":")).encode("utf8")
    return sha256(encoded).hexdigest(), len(rows), len(groups)


def endpoint(role, root, reference, *, tokenizer=None, skip_tokenizer=False):
    if role == "language":
        kind = "quantized" if (root / QUANTIZED_SHARDS[0]).is_file() else "dense"
        if kind == "dense" and reference:
            raise InputError(
                "Reference checks require the 27B quantized export. Omit --reference for dense weights."
            )
        if reference or not skip_tokenizer:
            if tokenizer is None:
                _file_check(root, "tokenizer.json", LANGUAGE_TOKENIZER, "27B")
            elif digest(require_file(tokenizer, "--tokenizer")) != LANGUAGE_TOKENIZER:
                raise InputError("Unexpected 27B tokenizer. Check the export revision.")
    elif role == "voice":
        kind = role
        _file_check(root, "tokenizer.model", VOICE_TOKENIZER, "3B")
    elif role in ("audio", "recognizer"):
        kind = role
        if role == "recognizer" or reference:
            for name, value in RECOGNIZER.items():
                _file_check(root, name, value, "15B")
    else:
        raise InputError("Unknown endpoint")
    layout, n, shards = _schema(root, kind)
    if layout != LAYOUTS[kind]:
        raise InputError(
            f"Incompatible {kind} tensor names, dtypes or dimensions. Check the export."
        )
    if reference:
        if kind == "quantized":
            _weight_check(root, QUANTIZED_SHARDS, "quantized")
        elif kind == "voice":
            _weight_check(root, VOICE, "voice")
        else:
            _file_check(root, INDEX, RECOGNIZER_INDEX, "15B")
            _weight_check(root, RECOGNIZER_SHARDS, "recognizer")
    return {
        **(
            {"tokenizer_checked": bool(reference or not skip_tokenizer)}
            if role == "language"
            else {}
        ),
        "format": kind,
        "layout_tensors": n,
        "layout_shards": shards,
        "weights_hashed": reference,
    }


def test_links(checkpoint, parent, duplex):
    """Perturb one input stream at a time, with fresh state for each call."""
    import torch
    from .backbone import LanguageWeights
    from .speech.layers import SpeechLayer

    stem = "four_tower_layer" if duplex else "s_layer"
    weights = LanguageWeights(parent, "cpu")
    gen = torch.Generator(device="cpu").manual_seed(7)
    count = 2 if duplex else 1
    results = {}
    with torch.inference_mode():
        for index in (0, 3):
            path = checkpoint / f"{stem}_{index:02d}.safetensors"
            layer = SpeechLayer(index, path, "cpu", 8 if duplex else 2, 2, duplex)
            base = weights.layer(index)
            language = torch.randn(count, 1, 5120, generator=gen).bfloat16()
            speech = torch.randn(count, 1, 1536, generator=gen).bfloat16()

            def distance(enabled):
                def target(sign):
                    l, s = language.clone(), speech.clone()
                    if duplex:
                        l[0] *= sign
                    else:
                        s[0] *= sign
                    y, _, _ = layer(
                        base, l, s, None, int(duplex or enabled), (enabled, True)
                    )
                    return y[-1].float()

                return (target(1) - target(-1)).norm()

            active, cut = distance(True), distance(False)
            if not (torch.isfinite(active) and active > 0 and cut == 0):
                raise InputError(f"Bridge intervention failed at layer {index}")
            results[str(index)] = {"active_norm": float(active), "cut_norm": float(cut)}
            del base, layer
    return {
        "direction": "L1 to L2" if duplex else "speech to language",
        "layers": results,
    }


def main(argv=None):
    p = Parser(prog="bridging-duo bridge", description=__doc__)
    p.add_argument(
        "root", type=Path, help="Parent directory of the companion checkpoints"
    )
    p.add_argument(
        "--task",
        choices=tuple(ROUTES),
        required=True,
        help="Route to check. Use render for code scoring, reply for joint scoring",
    )
    _location(p, "parent", "DUO_LANGUAGE", "27B quantized or indexed dense BF16 model")
    add_recognizer(p)
    _location(p, "editx", "DUO_VOICE", "3B voice model")
    p.add_argument(
        "--reference",
        action="store_true",
        help="Also hash the complete selected package and reference exports (quantized only for language)",
    )
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument(
        "--tokenizer",
        type=Path,
        metavar="FILE",
        help="Match the tokenizer supplied to ASR or TTS",
    )
    inputs.add_argument(
        "--ids-only",
        action="store_true",
        help="Check TTS with --token-ids instead of a text tokenizer",
    )
    p.add_argument(
        "--test-links",
        action="store_true",
        help="Run CPU bridge interventions on layers 0 and 3 of the duplex or Audio MoT model",
    )
    add_output(p)
    args = p.parse_args(argv)
    variant, roles = ROUTES[args.task]
    if args.tokenizer and (
        args.task not in ("tts", "asr", "features") or args.reference
    ):
        p.error("--tokenizer is for non-reference ASR and TTS checks")
    if args.ids_only and (args.task != "tts" or args.reference):
        p.error("--ids-only is for non-reference TTS checks")
    if args.test_links and args.task not in ("duplex", "asr", "features", "tts"):
        p.error("--test-links requires duplex, asr, features or tts")
    name = model_name(variant)
    if args.output and args.output.resolve().is_relative_to(
        (args.root / name).resolve()
    ):
        p.error("Choose an output location outside the selected checkpoint")
    locations = {
        "language": (args.parent, "--parent or DUO_LANGUAGE"),
        "audio": (args.recognizer, "--recognizer or DUO_RECOGNIZER"),
        "recognizer": (args.recognizer, "--recognizer or DUO_RECOGNIZER"),
        "voice": (args.editx, "--editx or DUO_VOICE"),
    }
    roots = {role: require_dir(*locations[role]) for role in roles}
    result = {"task": args.task, "checkpoint": name, "endpoints": {}}
    for role, root in roots.items():
        options = {}
        if role == "language":
            options["tokenizer"] = args.tokenizer
            options["skip_tokenizer"] = (
                args.ids_only
                or args.task == "duplex"
                or (
                    args.task in ("features", "asr")
                    and not args.tokenizer
                    and not (root / "tokenizer.json").exists()
                )
            )
        result["endpoints"][role] = endpoint(role, root, args.reference, **options)
    result["package"] = verify(args.root, name, checksum=args.reference, strict=True)
    if args.test_links:
        result["intervention"] = test_links(
            args.root / name, roots["language"], args.task == "duplex"
        )
    write_json(result, args.output)


if __name__ == "__main__":
    run_cli(main)
