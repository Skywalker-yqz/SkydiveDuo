"""CPU-only checks for local exports and Hugging Face snapshot layouts."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from safetensors.torch import save_file
import torch

from .backbone import LanguageWeights
from .cli import InputError
from .editx.recognition import Recognizer
from .frontend.aut import _load_audio
from .shards import INDEX, load_index, local_shard, read_indexed, read_shard


class ShardTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.parent = Path(tmp.name).resolve()
        self.root = self.parent / "model"
        self.root.mkdir()

    def write_index(self, mapping):
        (self.root / INDEX).write_text(json.dumps({"weight_map": mapping}))

    def test_invalid_names(self):
        for name in (
            None,
            [],
            1,
            "",
            "x.pt",
            ".safetensors",
            "x\0.safetensors",
            "../x.safetensors",
            "folder/x.safetensors",
            "folder\\x.safetensors",
            "C:x.safetensors",
            str(self.parent / "x.safetensors"),
        ):
            with self.subTest(name=name):
                with self.assertRaises(InputError):
                    local_shard(self.root, name)
                self.write_index({"a": "model.safetensors", "unused": name})
                with self.assertRaises(InputError):
                    load_index(self.root)

    def test_invalid_index(self):
        for data in (
            "[]",
            "{}",
            "bad",
            '{"weight_map": []}',
            '{"weight_map": {}}',
            '{"weight_map": {"": "a.safetensors"}}',
            '{"weight_map": {"a": "a.safetensors", "a": "b.safetensors"}}',
        ):
            (self.root / INDEX).write_text(data)
            with self.subTest(data=data), self.assertRaises(InputError):
                load_index(self.root)

    def test_rejects_external_links_and_invalid_files(self):
        other = self.parent / "other.safetensors"
        other.touch()
        (self.root / INDEX).symlink_to(other)
        with self.assertRaises(InputError):
            load_index(self.root)
        name = "model.safetensors"
        path = self.root / name
        path.symlink_to(other)
        with self.assertRaises(InputError) as error:
            local_shard(self.root, name)
        self.assertNotIn(name, str(error.exception))
        self.assertNotIn(str(self.root), str(error.exception))
        path.unlink()
        with self.assertRaises(InputError):
            local_shard(self.root, name)
        path.mkdir()
        with self.assertRaises(InputError):
            local_shard(self.root, name)
        path.rmdir()
        path.write_bytes(b"incomplete")
        with self.assertRaises(InputError):
            read_shard(self.root, name)

    def test_hub_snapshot(self):
        snap = self.root / "snapshots" / "revision"
        blobs = self.root / "blobs"
        snap.mkdir(parents=True)
        blobs.mkdir()
        name = "model.safetensors"
        (blobs / "index").write_text(json.dumps({"weight_map": {"x": name}}))
        save_file({"x": torch.ones(1)}, str(blobs / "weights"))
        (snap / INDEX).symlink_to("../../blobs/index")
        (snap / name).symlink_to("../../blobs/weights")
        alias = self.parent / "export"
        alias.symlink_to(snap, target_is_directory=True)
        self.assertEqual(local_shard(alias, name), blobs / "weights")
        self.assertEqual(read_indexed(alias, load_index(alias), "x")["x"].item(), 1)
        foreign = self.parent / "another" / "blobs" / "weights"
        foreign.parent.mkdir(parents=True)
        foreign.touch()
        (snap / name).unlink()
        (snap / name).symlink_to(foreign)
        with self.assertRaises(InputError):
            local_shard(snap, name)

    def test_exact_index_filtering(self):
        prefixes = (
            "model.layers.0.",
            "thinker.model.layers.0.",
            "thinker.audio_tower.",
        )
        mapping = {"model.embed_tokens.weight": "unused.safetensors"}
        for i in (1, 2):
            name = f"shard-{i}.safetensors"
            tensors = {}
            for prefix in prefixes:
                key = prefix + f"key{i}"
                mapping[key] = name
                tensors[key] = torch.tensor([float(i)])
                tensors[prefix + "unlisted"] = torch.zeros(1)
            save_file(tensors, str(self.root / name))
        self.write_index(mapping)
        dense = LanguageWeights(self.root).layer(0)
        recognizer = Recognizer.__new__(Recognizer)
        recognizer.root, recognizer.files, recognizer.device = self.root, mapping, "cpu"
        r = recognizer.read(prefixes[1])
        audio = _load_audio(self.root, (prefixes[2],))
        self.assertEqual(set(dense), {"key1", "key2"})
        self.assertEqual(set(r), set(dense))
        self.assertEqual(r["key1"].dtype, torch.bfloat16)
        self.assertEqual(set(audio), {"audio_tower.key1", "audio_tower.key2"})
        self.assertEqual(audio["audio_tower.key2"].item(), 2)
        mapping[prefixes[0] + "missing"] = "shard-1.safetensors"
        with self.assertRaises(InputError):
            read_indexed(self.root, mapping, prefixes[0])

    def test_single_audio_export(self):
        save_file(
            {"thinker.audio_tower.w": torch.ones(1), "unrelated": torch.zeros(1)},
            str(self.root / "model.safetensors"),
        )
        tensors = _load_audio(self.root, ("thinker.audio_tower.",))
        self.assertEqual(list(tensors), ["audio_tower.w"])
