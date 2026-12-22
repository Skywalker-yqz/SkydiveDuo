"""Contract tests for the public commands. No pretrained models are required."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

import torch

from .__main__ import main
from .cli import InputError, run_cli, write_json
from .editx import __main__ as editx
from .evaluation import __main__ as evaluation
from .verify import verify


class Commands(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.secret = "unsaved-" + self.root.name
        self.source = self.root / "turns.jsonl"
        self.out = self.root / "result.json"
        env = patch.dict(
            os.environ,
            {
                name: str(self.root / self.secret)
                for name in ("DUO_LANGUAGE", "DUO_RECOGNIZER", "DUO_VOICE")
            },
        )
        env.start()
        self.addCleanup(env.stop)

    def invoke(self, args, code=0):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                run_cli(lambda: main([str(v) for v in args]))
                result = 0
            except SystemExit as exc:
                result = exc.code
        self.assertEqual(result, code, err.getvalue())
        self.assertNotIn(str(self.root), err.getvalue())
        self.assertNotIn(self.secret, err.getvalue())
        self.assertNotIn(self.secret, out.getvalue())
        self.assertNotIn("Traceback", err.getvalue())
        return out.getvalue(), err.getvalue()

    def test_help_is_path_free(self):
        for name in (
            [],
            ["speech", "asr"],
            ["editx"],
            ["evaluate"],
            ["doctor"],
            ["verify"],
            ["frontend"],
        ):
            self.assertIn("--help", self.invoke(name + ["--help"])[0])

    def test_sanitized_failures(self):
        for args in (
            [self.secret],
            ["editx", self.root, "--bad", self.secret],
            ["speech", "probe", self.root, "--mode", self.secret],
            ["verify", self.root, "--variant", self.secret],
            ["doctor", "--device", self.secret],
            ["editx", self.root, "--steps", self.secret],
            ["editx", self.root, "--prefix", self.secret],
            ["speech", "encoder", self.root / "missing"],
            ["evaluate", self.source, "--validate-only"],
        ):
            self.invoke(args, 2)

    def test_output_is_exclusive_and_private(self):
        write_json({"language": "中文"}, self.out)
        self.assertEqual(json.loads(self.out.read_text())["language"], "中文")
        if os.name == "posix":
            self.assertEqual(self.out.stat().st_mode & 0o077, 0)
        self.invoke(["doctor", "--output", self.out], 2)
        with self.assertRaises(FileExistsError):
            write_json({}, self.out)

    def test_editx_validation_precedes_loading(self):
        prefix = self.root / "codes.json"
        prefix.write_text("[1,2,1025]")
        for options in (
            [],
            ["--prefix", prefix, "--steps", "3"],
            ["--max-tokens", "1", "--text", "x"],
            ["--text", " "],
            ["--steps", "961", "--text", "x"],
            ["--reference", prefix, "--text", "x"],
            ["--text", "x", "--wav", self.source],
        ):
            self.invoke(["editx", self.root, *options], 2)
        prefix.write_text("[1024]")
        self.invoke(["editx", self.root, "--prefix", prefix], 2)

    def test_explicit_paths_override_environment(self):
        text = self.root / "sentence.txt"
        text.write_text("hello", encoding="utf-8")
        with patch.object(editx, "check_editx"), patch.object(editx, "Voice") as voice:
            voice.return_value.generate.return_value = [0, 1]
            args = [
                "editx",
                self.root,
                "--parent",
                self.root,
                "--text-file",
                text,
                "--steps",
                "2",
                "--no-voice-text",
                "--output",
                self.out,
            ]
            self.invoke(args)
            self.assertEqual(voice.call_args.args[1], self.root)
            self.assertEqual(voice.call_args.args[2], self.root / self.secret)
            self.assertFalse(
                voice.return_value.generate.call_args.kwargs["include_text"]
            )
            self.assertEqual(json.loads(self.out.read_text())["text"], "hello")

    def test_jsonl_preflight(self):
        row = {"text": "example", "codes": [3, 4, 1124], "text_nats": math.log(2)}
        self.source.write_text(json.dumps(row))
        args = ["evaluate", self.source, "--joint", "--validate-only"]
        self.assertEqual(json.loads(self.invoke(args)[0])["tokens"], 3)
        for change in (
            {"codes": []},
            {"reference": [0, 1]},
            {"text_nats": float("inf")},
            {"prefix_length": True},
            {self.secret: 1},
        ):
            self.source.write_text(
                json.dumps(row) + "\n" + json.dumps({**row, **change})
            )
            self.assertIn("Line 2", self.invoke(args, 2)[1])
        self.source.write_text('{"codes":[1],"codes":[2]}')
        self.invoke(args, 2)

    def test_wav_root_and_symlink(self):
        audio = self.root / "audio"
        audio.mkdir()
        path = self.root / "example.wav"
        with wave.open(str(path), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", ""))
            f.writeframes(bytes(320))
        (audio / "escape.wav").symlink_to(path)
        (audio / "valid.wav").write_bytes(path.read_bytes())
        args = [
            "evaluate",
            self.source,
            "--validate-only",
            "--joint",
            "--wav-root",
            audio,
        ]
        for name in ("../example.wav", str(path), "escape.wav", "valid.wav"):
            self.source.write_text(
                json.dumps({"wav": name, "codes": [1], "text": "answer"})
            )
            self.invoke(args, 0 if name == "valid.wav" else 2)

    def test_end_to_end_metrics(self):
        self.source.write_text(
            json.dumps({"codes": [1, 2, 1025], "text": "ok", "text_nats": 3})
        )
        with patch.object(evaluation, "check_editx"), patch.object(
            evaluation, "Voice"
        ) as voice:
            voice.return_value.score.return_value = torch.zeros(3, 5120)
            result = json.loads(
                self.invoke(["evaluate", self.root, self.source, "--joint"])[0]
            )
        self.assertAlmostEqual(result["joint_nll"], math.log(5120) + 1, places=5)
        self.assertNotIn("text", result)

    def test_public_checkpoint_names(self):
        from . import model_name
        from .verify import MANIFEST_SHA256, PROFILES

        expected = {
            "duplex": "Bridging DUO",
            "audio-mot": "Bridging DUO-AudioMoT",
            "duo-editx": "Bridging DUO-EditX",
        }
        self.assertEqual(list(PROFILES), list(expected.values()))
        self.assertEqual(PROFILES.keys(), MANIFEST_SHA256.keys())
        for alias, name in expected.items():
            self.assertEqual(model_name(alias), name)
            self.assertEqual(model_name(name), name)

    def test_manifest_pin(self):
        folder = self.root / "Bridging DUO-AudioMoT"
        folder.mkdir()
        (folder / "SHA256SUMS").write_text("0" * 64 + "  fake.json\n")
        with self.assertRaisesRegex(InputError, "manifest"):
            verify(self.root, "audio-mot", checksum=False)
