"""Run the speech CLI with tiny local inputs and stand-ins for the model weights."""

import io
import json
import os
import unittest
import wave
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from ..cli import InputError
from . import Session
from . import __main__ as cli


class SpeechCommands(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in (
            "model.safetensors.index.json",
            "audio_mtp_head.safetensors",
            "interfaces.safetensors",
            "aut_8p33hz.safetensors",
            "aut_8p33hz_config.json",
            "mel_filters.npy",
        ):
            (self.root / name).touch()
        for stem in ("s_layer", "four_tower_layer"):
            for i in range(64):
                (self.root / f"{stem}_{i:02d}.safetensors").touch()
        self.wav = self.root / "example.wav"
        self.write_wav(1920 + 640)
        env = patch.dict(os.environ, DUO_LANGUAGE=tmp.name, DUO_RECOGNIZER=tmp.name)
        env.start()
        self.addCleanup(env.stop)

    def write_wav(self, count, rate=16000):
        with wave.open(str(self.wav), "wb") as f:
            f.setparams((1, 2, rate, count, "NONE", "uncompressed"))
            f.writeframes(np.arange(count, dtype="<i2").tobytes())

    def tokenizer(self):
        path = self.root / "tokenizer.json"
        Tokenizer(WordLevel({"hello": 0, "你好": 1})).save(str(path))
        return path

    def invoke(self, command, *args):
        out = io.StringIO()
        with redirect_stdout(out):
            cli.main([command, str(self.root), *map(str, args)])
        return json.loads(out.getvalue()) if out.getvalue() else None

    def test_help_and_syntax(self):
        for name in ("asr", "tts", "probe", "audio-mot", "duplex", "encoder"):
            out = io.StringIO()
            with redirect_stdout(out), self.assertRaises(SystemExit) as exc:
                cli.main([name, "--help"])
            self.assertEqual(exc.exception.code, 0)
            self.assertNotIn(str(self.root), out.getvalue())
            self.assertIn("--output", out.getvalue())
        for name, options in (
            ("tts", ["--text", "hello", "--token-ids", "1"]),
            ("tts", ["--token-ids", "-1"]),
            ("tts", ["--token-ids", "248320"]),
            ("tts", ["--text", "hello", "--bits", "4"]),
            ("probe", ["--wav", "x", "--mode", "invalid"]),
            ("probe", ["--wav", "x", "--max-ticks", "0"]),
            ("asr", ["--wav", "x", "--max-tokens", "-1"]),
            ("asr", ["--wa", "x"]),
            ("asr", []),
            ("asr", ["--wav", "x", "--features", "y.npy"]),
            ("probe", ["--features", "y.npy"]),
        ):
            with self.subTest(name=name, options=options):
                with redirect_stderr(io.StringIO()), self.assertRaises(
                    SystemExit
                ) as exc:
                    self.invoke(name, *options)
                self.assertEqual(exc.exception.code, 2)

    @patch.object(cli, "AudioMoT")
    @patch.object(cli, "AuT15B")
    def test_asr_from_wav(self, encoder, model):
        frontend = encoder.from_pretrained.return_value
        frontend.return_value = torch.ones(2, 2048)
        net = model.return_value
        net.recognize.return_value = [1]
        raw = self.invoke("asr", "--wav", self.wav)
        self.assertEqual(raw["token_ids"], [1])
        self.assertIsNone(raw["text"])
        self.tokenizer()
        out = self.invoke(
            "asr",
            "--wav",
            self.wav,
            "--max-tokens",
            7,
            "--prompt-ids",
            0,
            "--stop-ids",
            5,
            6,
            "--bits",
            8,
        )
        self.assertEqual(out["text"], "你好")
        self.assertEqual(frontend.call_args.args[0].numel(), 2560)
        self.assertEqual(model.call_args.kwargs["bits"], 8)
        net.recognize.assert_called_with(
            frontend.return_value, max_tokens=7, prompt_ids=[0], stop_ids=[5, 6]
        )

    @patch.object(cli, "AudioMoT")
    @patch.object(cli, "AuT15B")
    def test_saved_features_bypass_frontend(self, encoder, model):
        path = self.root / "frames.npy"
        net = model.return_value
        net.recognize.return_value = [0]
        self.tokenizer()
        for dtype in (np.float16, np.float32, np.float64, ">f4"):
            data = np.asfortranarray(np.arange(4096).reshape(2, 2048).astype(dtype))
            np.save(path, data, allow_pickle=False)
            with self.subTest(dtype=dtype), patch.dict(
                os.environ, DUO_RECOGNIZER="missing"
            ):
                result = self.invoke(
                    "asr",
                    "--features",
                    path,
                    "--max-tokens",
                    3,
                    "--prompt-ids",
                    1,
                    "--stop-ids",
                    5,
                    "--bits",
                    8,
                )
                self.assertEqual(
                    result, {"command": "asr", "token_ids": [0], "text": "hello"}
                )
                call = net.recognize.call_args
                self.assertEqual(
                    call.kwargs, {"max_tokens": 3, "prompt_ids": [1], "stop_ids": [5]}
                )
                actual = call.args[0]
                self.assertTrue(actual.is_contiguous())
                torch.testing.assert_close(
                    actual, torch.from_numpy(data.astype(np.float32))
                )
                self.assertEqual(model.call_args.kwargs["bits"], 8)
        encoder.from_pretrained.assert_not_called()

    @patch.object(cli, "AudioMoT")
    @patch.object(cli, "AuT15B")
    def test_saved_features_match_wav_route(self, encoder, model):
        frames = torch.linspace(-1, 1, 2048).reshape(1, 2048)
        encoder.from_pretrained.return_value.return_value = frames
        net = model.return_value
        net.recognize.return_value = [1]
        wav_result = self.invoke("asr", "--wav", self.wav)
        path = self.root / "features.npy"
        np.save(path, frames.numpy(), allow_pickle=False)
        with patch.dict(os.environ, DUO_RECOGNIZER=""):
            result = self.invoke("asr", "--features", path)
        self.assertEqual(result, wav_result)
        self.assertIsNone(result["text"])
        encoder.from_pretrained.assert_called_once()
        wav_call, saved_call = net.recognize.call_args_list
        torch.testing.assert_close(saved_call.args[0], wav_call.args[0])
        self.assertEqual(saved_call.kwargs, wav_call.kwargs)

    @patch.object(cli, "_model")
    @patch.object(cli, "AuT15B")
    def test_saved_feature_validation(self, encoder, model):
        path = self.root / "private-name.npy"
        for invalid in (
            np.empty((0, 2048)),
            np.zeros((2048,)),
            np.zeros((1, 2047)),
            np.zeros((1, 2, 2048)),
            np.zeros((1, 2048), dtype=np.uint8),
            np.zeros((1, 2048), dtype=np.complex64),
            np.zeros((1, 2048), dtype=object),
            np.full((1, 2048), np.nan),
            np.full((1, 2048), np.inf),
            np.full((1, 2048), np.finfo(np.float64).max),
        ):
            np.save(path, invalid)
            with self.subTest(shape=invalid.shape, dtype=invalid.dtype):
                with self.assertRaises(InputError) as exc:
                    self.invoke("asr", "--features", path)
                self.assertNotIn(path.name, str(exc.exception))
        path.write_bytes(b"invalid")
        for candidate in (path, self.wav, self.root / "absent.npy"):
            with self.assertRaises(InputError) as exc:
                self.invoke("asr", "--features", candidate)
            self.assertNotIn(str(candidate), str(exc.exception))
        model.assert_not_called()
        encoder.from_pretrained.assert_not_called()

    @patch.object(cli, "AudioMoT")
    def test_synthesis(self, model):
        self.tokenizer()
        text = self.root / "input.txt"
        text.write_text("你好", encoding="utf-8")
        cam = self.root / "voice.npy"
        np.save(cam, np.ones(192))
        net = model.return_value
        net.synthesize.return_value = [3, 1024]
        for option, value, expected in (
            ("--text", "hello", [0]),
            ("--text-file", text, [1]),
            ("--token-ids", 248319, [248319]),
        ):
            result = self.invoke("tts", option, value, "--max-ticks", 1, "--cam", cam)
            self.assertEqual(result["codes"], [3, 1024])
            self.assertEqual(net.synthesize.call_args.args[0], expected)
            self.assertEqual(net.synthesize.call_args.kwargs["min_ticks"], 1)
            torch.testing.assert_close(
                net.synthesize.call_args.kwargs["cam"], torch.ones(192)
            )
        net.cache_parent.return_value = net
        output = self.root / "codes.json"
        self.assertIsNone(
            self.invoke(
                "tts",
                "--token-ids",
                1,
                "--output",
                output,
                "--min-ticks",
                0,
                "--cache-parent",
            )
        )
        net.cache_parent.assert_called_once()
        self.assertEqual(json.loads(output.read_text())["codec"], "acoustic-25hz")

    @patch.object(cli, "Duo")
    @patch.object(cli, "StreamingEncoder")
    def test_probe_stream_and_tail(self, encoder, model):
        enc = encoder.return_value
        enc.push.return_value = torch.zeros(1, 2048)
        enc.finish.return_value = torch.ones(1, 2048)
        net = model.return_value
        state = Session(active=True)
        net.tick.return_value = ({"codes": [], "probability": 0.7}, state)
        result = self.invoke("probe", "--wav", self.wav, "--cut", "l1-l2")
        self.assertEqual([t["start_ms"] for t in result["ticks"]], [0, 120])
        self.assertFalse(result["truncated"])
        self.assertIs(net.tick.call_args.args[1], state)
        self.assertEqual(net.tick.call_args.kwargs["directions"], (False, True))
        self.assertEqual([len(c.args[0]) for c in enc.push.call_args_list], [1920, 640])
        enc.finish.assert_called_once()
        limited = self.invoke(
            "probe", "--wav", self.wav, "--max-ticks", 1, "--mode", "listen"
        )
        self.assertEqual(len(limited["ticks"]), 1)
        self.assertTrue(limited["truncated"])
        self.assertEqual(net.tick.call_args.kwargs["mode"], "listen")
        enc.finish.assert_called_once()

    @patch.object(cli, "_model")
    def test_preflight(self, model):
        for invalid in (
            np.zeros(191),
            np.full(192, np.nan),
            np.zeros(192, dtype=object),
        ):
            path = self.root / "voice.npy"
            np.save(path, invalid)
            with self.assertRaises(InputError):
                self.invoke("tts", "--token-ids", 1, "--cam", path)
        for options in (
            ("--text", "   "),
            ("--text", "hello"),
            ("--token-ids", 1, "--tokenizer", self.wav),
            ("--token-ids", 1, "--min-ticks", 2, "--max-ticks", 1),
        ):
            with self.assertRaises(InputError):
                self.invoke("tts", *options)
        for count, rate in ((639, 16000), (1920, 8000)):
            self.write_wav(count, rate)
            for name in ("asr", "probe"):
                with self.assertRaises(InputError):
                    self.invoke(name, "--wav", self.wav)
        model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
