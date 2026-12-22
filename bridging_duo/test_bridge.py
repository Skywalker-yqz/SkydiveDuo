"""Test bridge checks with tiny local fixtures."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save_file

from . import bridge
from .cli import InputError


class TestBridge(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def _dense(self, prefix="model.", filename="a.safetensors", size=3):
        key = prefix + "embed_tokens.weight"
        save_file(
            {key: np.ones((2, size), dtype=np.float32)}, str(self.root / filename)
        )
        index = {
            "weight_map": {key: filename, "model.visual.aux": "unused.safetensors"}
        }
        (self.root / bridge.INDEX).write_text(json.dumps(index))
        return bridge._schema(self.root, "dense")

    def test_signature_tracks_dimensions_and_normalizes_prefix(self):
        one = self._dense()
        self.assertEqual(one[1:], (1, 1))
        self.assertEqual(one, self._dense("model.language_model.", "b.safetensors"))
        self.assertNotEqual(one, self._dense(size=4))

    def test_outside_shard_rejected(self):
        mapping = {
            "weight_map": {"model.embed_tokens.weight": "../private.safetensors"}
        }
        (self.root / bridge.INDEX).write_text(json.dumps(mapping))
        with self.assertRaises(InputError) as exc:
            bridge._schema(self.root, "dense")
        self.assertNotIn("private", str(exc.exception))

    def test_bad_tokenizer(self):
        (self.root / "tokenizer.json").write_text("{}")
        with self.assertRaisesRegex(InputError, "tokenizer"):
            bridge.endpoint("language", self.root, False)

    def test_dense_is_not_quantized(self):
        with self.assertRaisesRegex(InputError, "quantized"):
            bridge.endpoint("language", self.root, True)

    def test_weight_digest_includes_filenames(self):
        name = "a.safetensors"
        self._dense()
        value = bridge.digest(self.root / name)
        expected = sha256(f"{value}  {name}\n".encode()).hexdigest()
        with patch.dict(bridge.WEIGHTS, {"voice": expected}):
            bridge._weight_check(self.root, [name], "voice")
            (self.root / name).rename(self.root / "b.safetensors")
            with self.assertRaisesRegex(InputError, "checksum"):
                bridge._weight_check(self.root, ["b.safetensors"], "voice")

    def test_routes_use_only_required_endpoints(self):
        for task, expected in (
            ("encoder", []),
            ("duplex", ["language"]),
            ("tts", ["language"]),
            ("features", ["language"]),
            ("asr", ["language", "audio"]),
            ("render", ["language", "voice"]),
            ("reply", ["language", "voice", "recognizer"]),
        ):
            with self.subTest(task=task), patch.object(
                bridge, "verify", return_value={}
            ), patch.object(
                bridge, "endpoint", return_value={}
            ) as check, redirect_stdout(
                StringIO()
            ) as output:
                path = str(self.root)
                bridge.main(
                    [
                        path,
                        "--task",
                        task,
                        "--parent",
                        path,
                        "--recognizer",
                        path,
                        "--editx",
                        path,
                    ]
                )
                self.assertEqual(
                    list(json.loads(output.getvalue())["endpoints"]), expected
                )
                self.assertEqual(
                    [call.args[0] for call in check.call_args_list], expected
                )
                self.assertNotIn(path, output.getvalue())

    def test_single_file_audio_matches_index(self):
        audio = "thinker.audio_tower.proj.weight"
        data = {audio: np.ones((4, 3), np.float32), "other": np.zeros(1, np.float32)}
        save_file(data, str(self.root / "model.safetensors"))
        single = bridge._schema(self.root, "audio")
        self.assertEqual(single[1:], (1, 1))
        (self.root / bridge.INDEX).write_text(
            json.dumps({"weight_map": {audio: "model.safetensors"}})
        )
        self.assertEqual(single, bridge._schema(self.root, "audio"))

    def test_tokenizer_only_when_used(self):
        self._dense()
        with patch.dict(
            bridge.LAYOUTS, {"dense": bridge._schema(self.root, "dense")[0]}
        ):
            output = bridge.endpoint("language", self.root, False, skip_tokenizer=True)
            self.assertFalse(output["tokenizer_checked"])
            with self.assertRaises(InputError):
                bridge.endpoint("language", self.root, False)
            supplied = self.root / "other.json"
            supplied.write_bytes(b"test")
            with patch.object(bridge, "LANGUAGE_TOKENIZER", bridge.digest(supplied)):
                result = bridge.endpoint(
                    "language", self.root, False, tokenizer=supplied
                )
                self.assertTrue(result["tokenizer_checked"])
