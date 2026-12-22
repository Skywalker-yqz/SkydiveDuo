"""CPU-only checks. All inputs and parameters are generated locally for these tests."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

from . import AudioMoT, Duo, LinkTuner, Session, SpeechGate
from .duplex import select_code, speaking
from .layers import SpeechLayer


class LayersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Small full-attention layer with the same factorization and key names.
        rng = torch.Generator().manual_seed(12)

        def rand(*shape):
            return torch.randn(*shape, generator=rng) * 0.04

        base = {
            name + ".weight": torch.zeros(128)
            for name in ("input_layernorm", "post_attention_layernorm")
        }
        for name in ("q", "k"):
            base[f"self_attn.{name}_norm.weight"] = torch.zeros(64)
        side = {
            "in_norm_S": torch.zeros(128),
            "post_norm_S": torch.zeros(128),
            "q_norm_S": torch.zeros(64),
            "k_norm_S": torch.zeros(64),
        }
        for name, dim in zip(
            ("q", "k", "v", "o", "gate", "up", "down"),
            (256, 64, 64, 128, 128, 128, 128),
        ):
            module = "self_attn" if name in ("q", "k", "v", "o") else "mlp"
            base[f"{module}.{name}_proj.weight"] = rand(dim, 128)
            side[f"{name}_ss.w_latent"] = rand(dim, 128)

        def link(name, *dims):
            side[name + ".A.weight"] = rand(8, 128)
            if not dims:
                side[name + ".B.weight"] = rand(128, 8)
            else:
                for i, width in enumerate(dims):
                    side[f"{name}.B_list.{i}.weight"] = rand(width, 8)

        for direction in ("l2s", "s2l"):
            link("attn_qkv_" + direction, 256, 64, 64)
            link("ffn_gu_" + direction, 128, 128)
        for tag in ("o", "down"):
            for suffix in ("l2s", "s2l", "ll_alora"):
                link(tag + "_" + suffix)
        link("c_sym_o")
        link("c_sym_ffn_down")
        link("c_sym_ffn_gu", 128, 128)
        side = {
            key if key.startswith("c_sym_") else "s_sym." + key: value
            for key, value in side.items()
        }
        with TemporaryDirectory() as d:
            path = Path(d) / "layer.safetensors"
            save_file(side, str(path))
            cls.layer = SpeechLayer(3, path, "cpu", 8, 8, True)
        cls.base = base
        cls.l = rand(2, 3, 128).bfloat16()
        cls.s = rand(2, 3, 128).bfloat16()

    def test_mask_and_bridge_gradients(self):
        speech = self.s.clone().requires_grad_(True)
        language, _, _ = self.layer(self.base, self.l, speech, None, 1, (True, True))
        language[1].float().sum().backward()
        self.assertGreater(float(speech.grad[0].abs().max()), 0)
        changed = self.s.clone()
        changed[0] *= -1
        before = self.layer(self.base, self.l, self.s, None, 1, (False, True))[0]
        after = self.layer(self.base, self.l, changed, None, 1, (False, True))[0]
        self.assertTrue(torch.equal(before[1], after[1]))
        self.assertFalse(torch.equal(before[0], after[0]))
        pure_a = self.layer(self.base, self.l, self.s, None, 0, (False, False))[0]
        pure_b = self.layer(self.base, self.l, changed, None, 0, (False, False))[0]
        self.assertTrue(torch.equal(pure_a, pure_b))

    def test_train_crosslinks_without_modifying_base(self):
        class SmallStack:
            def __init__(self, layer):
                self.layers = [layer]

            def forward(self, *args):
                return self.layers[0](*args)

        model = SmallStack(self.layer)
        ports = {0: ("c_sym_o", "ffn_gu_s2l")}
        args = (self.base, self.l, self.s, None, 1, (True, True))
        before = model.forward(*args)[0]
        tuner = LinkTuner(model, ports)
        self.assertEqual(len(tuner.state_dict()), 5)
        actual = tuner(*args)[0]
        torch.testing.assert_close(before, actual)
        actual[1].float().sum().backward()
        for param in tuner.parameters():
            self.assertGreater(float(param.grad.abs().sum()), 0)
        torch.optim.SGD(tuner.parameters(), lr=0.02).step()
        self.assertTrue(torch.equal(before, model.forward(*args)[0]))
        updated = tuner(*args)[0]
        self.assertFalse(torch.equal(before, updated))
        loaded = LinkTuner(model, ports)
        loaded.load_state_dict(tuner.state_dict())
        torch.testing.assert_close(loaded(*args)[0], updated)
        for bad in ({}, {0: ("gate_ss",)}, {1: ("c_sym_o",)}):
            with self.assertRaises(ValueError):
                LinkTuner(model, bad)

    def test_chunked_forward(self):
        def run(l, s, state=None):
            return self.layer(self.base, l, s, state, 1, (True, True))

        full = run(self.l, self.s)
        first = run(self.l[:, :2], self.s[:, :2])
        tail = run(self.l[:, 2:], self.s[:, 2:], first[2])
        for i in (0, 1):
            torch.testing.assert_close(
                full[i], torch.cat((first[i], tail[i]), dim=1), atol=0.002, rtol=0.02
            )
            self.assertEqual(first[2][i][0].size(1), 2)
            self.assertEqual(tail[2][i][0].size(1), 3)

    def test_missing_language_weights(self):
        with TemporaryDirectory() as d, self.assertRaises(FileNotFoundError):
            AudioMoT(d, d)


class PairTest(unittest.TestCase):
    def test_second_code_matches_gru_cell(self):
        # A small checkpoint-compatible prediction head with the full acoustic range.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(124)
            cell = torch.nn.GRUCell(8, 8)
            model = AudioMoT.__new__(AudioMoT)
            model.device = torch.device("cpu")
            model.mtp = {
                "ctx_proj.0.weight": torch.ones(16),
                "ctx_proj.0.bias": torch.zeros(16),
                "ctx_proj.1.weight": torch.randn(8, 16),
                "tok_emb.weight": torch.randn(5136, 8),
                "phase_emb.weight": torch.randn(5, 8),
                "step_emb.weight": torch.randn(7, 8),
                "norm.weight": torch.ones(8),
                "norm.bias": torch.zeros(8),
                "out_audio.weight": torch.randn(5120, 8),
                **{"gru." + k: v for k, v in cell.state_dict().items()},
            }
            context = torch.randn(2, 16)
            first = torch.tensor([0, 4095])
            actual = model.second_logits(context, first)
            w = model.mtp
            h = (
                torch.nn.functional.layer_norm(context, (16,))
                @ w["ctx_proj.1.weight"].T
            )
            inputs = (
                w["tok_emb.weight"][[1024, 5119]]
                + w["phase_emb.weight"][3]
                + w["step_emb.weight"][0]
            )
            next_h = cell(torch.nn.functional.silu(inputs), h)
            expected = (
                torch.nn.functional.layer_norm(next_h, (8,))
                @ w["out_audio.weight"][1024:].T
            )
            torch.testing.assert_close(actual, expected)
            with self.assertRaises(ValueError):
                model.second_logits(context, [4096, 0])


class GateTest(unittest.TestCase):
    def test_gate_update(self):
        seed = {
            "outspoken_head.weight": torch.zeros(1, 8),
            "outspoken_head.bias": torch.zeros(1),
        }
        gate = SpeechGate(seed)
        h = torch.ones(5, 4, requires_grad=True)
        loss = gate.update(
            {"l2": h, "s2": h}, [1], torch.optim.SGD(gate.parameters(), lr=0.01)
        )
        self.assertGreater(loss, 0)
        self.assertGreater(float(gate(h, h).mean().detach()), 0)
        self.assertEqual(seed["outspoken_head.weight"].abs().sum().item(), 0)
        self.assertIsNone(h.grad)

    def test_thresholds_and_codebooks(self):
        self.assertTrue(speaking(True, 0.4, "auto"))
        self.assertFalse(speaking(False, 0.4, "auto"))
        for mode in ("think", "listen", "tool_call", "await_tool", "barge_in"):
            self.assertFalse(speaking(True, 1.0, mode))
        audio = torch.arange(5120)
        ctrl = torch.zeros(16)
        self.assertEqual(
            [select_code(audio, ctrl, i, False) for i in range(5)],
            [1023, 1023, 5119, 5119, 5119],
        )
        ctrl[1] = 6000
        self.assertIsNone(select_code(audio, ctrl, 0, False))
        self.assertEqual(select_code(audio, ctrl, 1, False), 1023)

    def test_silent_tick_preserves_state(self):
        class TestClock:
            tick = Duo.tick

            def forward(self, slots, state, directions):
                history = (state or ()) + tuple(slots)
                return {
                    "outspoken": torch.tensor([8.0]),
                    "audio": torch.arange(5120)[None],
                    "controls": torch.zeros((1, 16)),
                }, history

        clock = TestClock()
        frame = torch.ones(2048)
        result, session = clock.tick(frame, Session(), mode="auto")
        self.assertEqual(len(result["codes"]), 5)
        self.assertIs(session.cache[0].frame, frame)
        self.assertEqual(session.cache[0].control, 1)
        self.assertIsNone(session.cache[0].code)
        self.assertEqual(session.cache[1].code, result["codes"][0])
        self.assertIsNone(session.cache[1].control)
        self.assertTrue(all(slot.frame is None for slot in session.cache[1:]))
        muted, next_session = clock.tick(frame, session, mode="barge_in")
        self.assertEqual(muted["codes"], [])
        self.assertEqual(len(next_session.cache), 10)
        self.assertEqual(next_session.last_control, 1)
        self.assertEqual(next_session.cache[5].phase, 4)
        self.assertIsNone(next_session.cache[5].control)
        self.assertEqual(next_session.cache[6].control, 1)
        self.assertEqual(len(session.cache), 5)


if __name__ == "__main__":
    unittest.main()
