"""Run Bridging DUO with local model files."""

import importlib
import sys

from .cli import Parser, run_cli


COMMANDS = {
    "doctor": ("doctor", "Check runtime and optional companion model headers"),
    "verify": ("verify", "Verify checkpoint layouts and SHA-256 checksums"),
    "bridge": ("bridge", "Check the checkpoint and external components for a task"),
    "frontend": ("frontend.check", "Check the waveform frontend using synthetic tones"),
    "speech": (
        "speech.__main__",
        "Transcribe, synthesize codes, or probe duplex states",
    ),
    "editx": ("editx.__main__", "Plan a spoken reply or continue audio codes"),
    "evaluate": (
        "evaluation.__main__",
        "Validate JSONL or score DuoCodec and dialogue plans",
    ),
}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    p = Parser(
        prog="bridging-duo",
        description=__doc__,
        epilog="Use bridging-duo COMMAND --help for options.",
    )
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")
    for name, (_, description) in COMMANDS.items():
        sub.add_parser(name, help=description)
    name = p.parse_args(args[:1]).command
    module = importlib.import_module("." + COMMANDS[name][0], package=__package__)
    return module.main(args[1:])


def entrypoint():
    return run_cli(main)


if __name__ == "__main__":
    entrypoint()
