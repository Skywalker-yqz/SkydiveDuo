"""Shared arguments and local I/O for the Bridging DUO command line."""

import argparse
from contextlib import contextmanager, redirect_stdout
import json
import os
from pathlib import Path
import re
import sys
import wave


class InputError(ValueError):
    """A short, public diagnostic containing no user data or file paths."""


def positive_int(value):
    try:
        n = int(value)
    except (ValueError, TypeError):
        n = 0
    if n <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def _device(value):
    if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", value):
        raise argparse.ArgumentTypeError("use cpu, cuda or cuda:N")
    if value.startswith("cuda"):
        import torch

        index = int(value.split(":")[1]) if ":" in value else 0
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise argparse.ArgumentTypeError(
                "requested accelerator unavailable, try cpu"
            )
    return value


def _output(value):
    path = Path(value).expanduser()
    if path.is_symlink() or path.exists():
        raise argparse.ArgumentTypeError(
            "choose a new output file, overwriting is disabled"
        )
    if not path.parent.is_dir():
        raise argparse.ArgumentTypeError("output directory does not exist")
    return path


class _Help(argparse.HelpFormatter):
    def _get_help_string(self, action):
        # Path defaults can be derived from the caller's environment.
        text = action.help or ""
        default = action.default
        if (
            action.option_strings
            and action.nargs != 0
            and default is not None
            and default != argparse.SUPPRESS
            and not isinstance(default, Path)
            and "%(default)" not in text
        ):
            text += " (default: %(default)s)"
        return text


class Parser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("allow_abbrev", False)
        kwargs.setdefault("formatter_class", _Help)
        super().__init__(*args, **kwargs)

    def error(self, message):
        # argparse normally repeats raw argument values, including mistyped paths.
        if message.startswith("unrecognized arguments:"):
            message = "unrecognized arguments, see --help for the supported options"
        elif "invalid choice:" in message:
            message = (
                message.split("invalid choice:", 1)[0] + "invalid choice, see --help"
            )
        elif "invalid " in message and " value:" in message:
            message = message.split(" value:", 1)[0] + " value"
        elif "ignored explicit argument" in message:
            message = "unexpected value for an option that takes no arguments"
        super().error(message)


def require_file(path, label):
    if path is None or not Path(path).is_file():
        raise InputError(f"{label} requires a local file")
    return Path(path)


def require_dir(path, label):
    if path is None or not Path(path).is_dir():
        raise InputError(f"{label} requires a local directory")
    return Path(path)


def _location(parser, name, variable, description):
    value = os.environ.get(variable)
    parser.add_argument(
        "--" + name,
        type=Path,
        metavar="DIR",
        default=Path(value) if value else None,
        help=f"{description} (or set {variable})",
    )


def add_recognizer(parser):
    _location(
        parser, "recognizer", "DUO_RECOGNIZER", "Frozen 15B acoustic model directory"
    )


def add_output(parser):
    parser.add_argument(
        "--output",
        type=_output,
        metavar="FILE",
        help="Write a new JSON file instead of printing to stdout",
    )


def add_runtime(parser, *, parent=False, output=False):
    if parent:
        _location(parser, "parent", "DUO_LANGUAGE", "Frozen 27B language directory")
    parser.add_argument(
        "--device",
        type=_device,
        default="cpu",
        metavar="DEVICE",
        help="Torch device, cpu or cuda[:N]",
    )
    if output:
        add_output(parser)


def add_editx(parser):
    add_runtime(parser, parent=True, output=True)
    add_recognizer(parser)
    _location(parser, "editx", "DUO_VOICE", "Frozen 3B voice directory")
    parser.add_argument(
        "--resident",
        action="store_true",
        help="Keep expanded language weights in memory (about 55 GB plus branches)",
    )


def check_editx(args, *, listen):
    checkpoint = require_dir(args.checkpoint, "checkpoint")
    require_file(
        checkpoint / "model.safetensors", "Bridging DUO-EditX model.safetensors"
    )
    parent = require_dir(args.parent, "--parent or DUO_LANGUAGE")
    require_file(parent / "tokenizer.json", "27B tokenizer.json")
    if not (parent / "embed_norm_head.safetensors").is_file():
        require_file(
            parent / "model.safetensors.index.json",
            "27B language index or quantized export",
        )
    voice = require_dir(args.editx, "--editx or DUO_VOICE")
    for name in ("tokenizer.model", "model-00001.safetensors"):
        require_file(voice / name, "3B " + name)
    if listen:
        recognizer = require_dir(args.recognizer, "--recognizer or DUO_RECOGNIZER")
        for name in ("config.json", "model.safetensors.index.json", "tokenizer.json"):
            require_file(recognizer / name, "15B " + name)


def _new_file(name, flags):
    return os.open(name, flags, 0o600)


def write_json(result, output=None):
    text = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
    if output is None:
        print(text)
    else:
        with open(output, "x", encoding="utf-8", opener=_new_file) as stream:
            stream.write(text + "\n")


@contextmanager
def _console_output():
    """Keep native libraries' startup banners out of the CLI's JSON stream."""
    if sys.stdout is not sys.__stdout__ or not sys.stdout or sys.stdout.fileno() != 1:
        yield
        return
    sys.stdout.flush()
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as console, open(
        os.devnull, "w"
    ) as sink:
        try:
            os.dup2(sink.fileno(), 1)
            with redirect_stdout(console):
                yield
        finally:
            os.dup2(console.fileno(), 1)


def run_cli(main):
    """Guard console entry points. Python callers can call main(argv) directly."""
    try:
        with _console_output():
            return main()
    except InputError as exc:
        message = str(exc)
    except (UnicodeError, json.JSONDecodeError):
        message = "Expected valid UTF-8 JSON input or configuration."
    except (wave.Error, EOFError):
        message = "Expected a complete 16 kHz mono PCM16 WAV file."
    except FileExistsError:
        message = "Choose a new output file. Overwriting is disabled."
    except (OSError, MemoryError):
        message = "Could not access local files or allocate memory. Check paths, permissions and space."
    except (ImportError, ModuleNotFoundError):
        message = "A required dependency is unavailable. Check the installation guide."
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except Exception as exc:
        # Library exceptions may contain arbitrary text from local files.
        if type(exc).__name__ == "OutOfMemoryError":
            message = (
                "Device out of memory. Use shorter inputs or disable weight caching."
            )
        else:
            message = "Execution failed. Check input format, model compatibility and available memory."
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(2)
