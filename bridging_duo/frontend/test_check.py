"""Synthetic frontend CLI checks with no external model or audio dependencies."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from ..cli import InputError
from . import check


class _Encoder(torch.nn.Module):
    def __init__(self, adapter):
        super().__init__()
        self.adapter = adapter

    def forward(self, waveform):
        n = len(waveform) // 1280
        if self.adapter and len(waveform) >= 160:
            n = max(1, n)
        return waveform.new_ones((n, 2048))


class FrontendCheck(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.path = Path(directory.name)
        self.addCleanup(directory.cleanup)
        (self.path / "model.safetensors").touch()

    @patch.object(check.AuT15B, "from_pretrained")
    def test_default_is_weight_free(self, load):
        out = io.StringIO()
        with patch.dict(os.environ, DUO_RECOGNIZER=str(self.path)), redirect_stdout(
            out
        ):
            check.main([])
        result = json.loads(out.getvalue())
        self.assertEqual(result["mel_filters"], [201, 128])
        self.assertEqual(result["aligned_frames"], 112)
        self.assertEqual(result["encoders"], {})
        self.assertNotIn(str(self.path), out.getvalue())
        load.assert_not_called()

    @patch.object(check.AuT15B, "from_pretrained")
    def test_both_and_single_mode(self, load):
        load.side_effect = lambda directory, mode, device: _Encoder(mode == "duo-editx")
        target = self.path / "report.json"
        check.main([str(self.path), "--output", str(target)])
        encoders = json.loads(target.read_text())["encoders"]
        self.assertEqual(encoders["audio-mot"]["frames"], [0, 0, 0, 0, 1, 13, 25])
        self.assertEqual(encoders["duo-editx"]["frames"], [0, 0, 1, 1, 1, 13, 25])
        out = io.StringIO()
        with redirect_stdout(out):
            check.main(
                [
                    "--recognizer",
                    str(self.path),
                    "--mode",
                    "audio-mot",
                    "--device",
                    "cpu",
                ]
            )
        self.assertEqual(list(json.loads(out.getvalue())["encoders"]), ["audio-mot"])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            check.main(["--output", str(target)])

    def test_reject_invalid_options_and_data(self):
        with self.assertRaises(InputError):
            check.main(["--mode", "audio-mot"])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            check.main([str(self.path), "--recognizer", str(self.path)])
        with patch.object(check, "_mel_filters", return_value=torch.zeros(201, 128)):
            with self.assertRaises(InputError):
                check.check()
        with patch.object(
            check.AuT15B, "from_pretrained", return_value=_Encoder(False)
        ):
            with self.assertRaises(InputError):
                check.check(self.path, mode="duo-editx")


if __name__ == "__main__":
    unittest.main()
