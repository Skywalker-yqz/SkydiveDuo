"""CPU checks for local language shards, causal caches and groupwise projections."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from .backbone import LanguageWeights, fa, gdn, levels, projection, rotate


class LanguageWeightsTest(unittest.TestCase):
    def test_dense_interfaces(self):
        for prefix in ("model.", "model.language_model."):
            for dtype in (torch.float16, torch.float32, torch.bfloat16):
                with self.subTest(prefix=prefix, dtype=dtype):
                    with TemporaryDirectory() as d:
                        self.check_dense_shards(Path(d), prefix, dtype)

    def check_dense_shards(self, root, prefix, dtype):
        rng = torch.Generator().manual_seed(3)
        embed = torch.randn(12, 8, dtype=dtype, generator=rng)
        head = torch.randn(12, 8, dtype=dtype, generator=rng)
        norm = torch.randn(8, dtype=dtype, generator=rng)
        proj = torch.randn(8, 8, dtype=dtype, generator=rng)
        shards = {
            "a.safetensors": {
                prefix + "embed_tokens.weight": embed,
                prefix + "layers.0.self_attn.q_proj.weight": proj,
            },
            "b.safetensors": {prefix + "norm.weight": norm, "lm_head.weight": head},
        }
        mapping = {}
        for name, tensors in shards.items():
            save_file(tensors, str(root / name))
            mapping.update({key: name for key in tensors})
        (root / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": mapping}), encoding="utf-8"
        )

        model = LanguageWeights(root)
        self.assertFalse(model.quantized)
        torch.testing.assert_close(model.head("norm.weight"), norm)
        torch.testing.assert_close(model.head("embed_tokens.weight"), embed.bfloat16())
        torch.testing.assert_close(model.head("lm_head.weight"), head.bfloat16())
        layer = model.layer(0)
        torch.testing.assert_close(layer["self_attn.q_proj.weight"], proj)
        ids = torch.tensor([[0, 4, 11]])
        x = F.embedding(ids, model.head("embed_tokens.weight"))
        y = projection(layer, "self_attn.q_proj", x)
        logits = F.linear(y, model.head("lm_head.weight"))
        features = F.linear(embed[ids].bfloat16(), proj.bfloat16())
        expected = F.linear(features, head.bfloat16())
        torch.testing.assert_close(logits, expected)

    def test_quantized_export_preserves_head_dtype(self):
        with TemporaryDirectory() as d:
            heads = {
                "embed_tokens.weight": torch.ones(8, 4, dtype=torch.float16),
                "lm_head.weight": torch.ones(8, 4, dtype=torch.float32),
            }
            save_file(heads, str(Path(d) / "embed_norm_head.safetensors"))
            model = LanguageWeights(d)
            self.assertTrue(model.quantized)
            for key, value in heads.items():
                torch.testing.assert_close(model.head(key), value)


class CacheTest(unittest.TestCase):
    def check_chunks(self, fn, inputs, weights, **options):
        expected, final = fn(*inputs, *weights, **options)
        state = None
        pieces = []
        for start, end in ((0, 2), (2, 3), (3, 7), (7, 9)):
            chunk = [x[:, start:end] for x in inputs]
            out, state = fn(*chunk, *weights, state=state, **options)
            pieces.append(out)
        torch.testing.assert_close(torch.cat(pieces, 1), expected)
        torch.testing.assert_close(state, final)

    def test_gdn(self):
        # Two key heads, four value heads and a four-tap convolution.
        rng = torch.Generator().manual_seed(5)
        inputs = [torch.randn(2, 9, n, generator=rng) for n in (32, 16, 4, 4)]
        weights = [torch.randn(32, 1, 4, generator=rng)]
        weights.extend(torch.randn(4, generator=rng) for _ in range(3))
        self.check_chunks(gdn, inputs, weights)

    def test_fa(self):
        # Four gated query heads, two KV heads and partial rotary embeddings.
        rng = torch.Generator().manual_seed(7)
        inputs = [torch.randn(2, 9, n, generator=rng) for n in (64, 16, 16)]
        weights = [torch.randn(8, generator=rng) for _ in range(2)]
        self.check_chunks(fa, inputs, weights, rot_dim=4)


class QuantizationTest(unittest.TestCase):
    def test_signed_rotation_and_projection(self):
        rng = torch.Generator().manual_seed(9)
        x = torch.randn(2, 3, 256, generator=rng)
        signs = torch.randint(2, (256,), generator=rng) * 2 - 1
        # Independent dense Walsh-Hadamard matrix for two 128-wide blocks.
        h = torch.ones(1, 1)
        for _ in range(7):
            h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
        expected = ((x * signs).view(2, 3, 2, 128) @ (h / 128**0.5)).reshape_as(x)
        torch.testing.assert_close(rotate(x, signs), expected)

        name = "mlp.down_proj"
        codes = torch.arange(256).to(torch.uint8)
        codes = torch.stack((codes, codes.flip(0)))
        scales = torch.tensor([[0.25, 1.0], [1.5, 0.5]], dtype=torch.float16)
        layer = {"su_dn": signs, name + ".c8": codes, name + ".scale_fp16": scales}
        for bits in (2, 3, 4, 8):
            with self.subTest(bits=bits):
                ids = codes.long() // (2 ** (8 - bits))
                dense = levels(bits, "cpu")[ids] * scales.repeat_interleave(128, dim=1)
                torch.testing.assert_close(
                    projection(layer, name, x, bits),
                    F.linear(expected, dense),
                    atol=3e-5,
                    rtol=1e-5,
                )


if __name__ == "__main__":
    unittest.main()
