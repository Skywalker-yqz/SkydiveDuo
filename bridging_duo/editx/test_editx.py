import unittest
import torch
from .voice import AUDIO, PORTS, SIZE, Voice, alibi, project_ports, schedule
from .recognition import blocks
from .dialogue import plan, END
from .hearing import exchange


class TestBridges(unittest.TestCase):
    def test_score_with_heads(self):
        class SmallVoice(Voice):
            def __init__(self):
                self.device = "cpu"
                self.v = {"lm_head.weight": torch.ones(74752, 1, dtype=torch.bfloat16)}
                self.w = {
                    "eos_v_fc1.weight": torch.tensor([[0.5]]),
                    "eos_v_fc1.bias": torch.tensor([-1.0]),
                    "eos_v_fc2.weight": torch.tensor([[2.0]]),
                    "eos_v_fc2.bias": torch.tensor([0.25]),
                }

            def prepare(self, steps, *, text):
                _, anchors = schedule([1], [2, 3, END], steps)
                eos = torch.tensor(anchors, dtype=torch.float32)[:, None]
                return [1, 4], None, None, eos, torch.cat((-eos, eos), -1)

            def _run(self, ids, bias, features, cam, steps):
                self.inputs = ids
                return torch.arange(steps, dtype=torch.bfloat16)[:, None]

        voice = SmallVoice()
        codes = [1, 2, 1024, 1025, 1026] * 2 + [3]
        for n, full in ((1, False), (10, True), (11, False)):
            with self.subTest(n=n, full=full):
                prompt = {"text": "hello", "full": full}
                out = voice.score_with_heads(codes[:n], **prompt)
                shifted = [1, 4] + [AUDIO + c for c in codes[: n - 1]]
                self.assertEqual(voice.inputs, shifted)
                self.assertEqual(out["logits"].shape, (n, 74752 if full else SIZE))
                plain = voice.score(codes[:n], **prompt)
                self.assertTrue(torch.equal(out["logits"], plain))
                self.assertTrue(all(t.dtype == torch.float32 for t in out.values()))
                hidden = torch.arange(n).float() * 0.5 - 1
                expected = 2 * hidden * hidden.sigmoid() + 0.25
                torch.testing.assert_close(out["eos_v_logits"], expected)
                anchors = torch.tensor([2.0, 3.0])[: (n + 9) // 10]
                torch.testing.assert_close(out["eos_t_logits"], anchors)
                torch.testing.assert_close(
                    out["gate_t_logits"], torch.stack((-anchors, anchors), dim=-1)
                )

    def test_schedule(self):
        ids, anchors = schedule([1, 2], [3, 4, 5, 6, END], 41)
        self.assertEqual(ids, [1, 2, 3, 4, 5, 6, END, -2, -2])
        self.assertEqual(anchors, [3, 5, 6, 7, 8])
        self.assertEqual(schedule([1, 2], [3, 4, 5, 6, END], 19)[1], anchors[:2])
        self.assertEqual(schedule([5], [END], 21), ([5, END, -2, -2], [1, 2, 3]))

    def test_ports_and_gradients(self):
        w = {}
        for name in PORTS:
            p = "link_L2_V.0.l2_to_v_" + name + "."
            w[p + "a.weight"] = torch.ones(4, 2, requires_grad=True)
            w[p + "b.weight"] = torch.ones(1, 4, requires_grad=True)
            w[p + "phase_gamma"] = torch.arange(10.0)[:, None].expand(10, 4)
            if name != "ffn_dn":
                p = "link_CAM_V.0.c_" + name + "."
                w[p + "a.weight"] = torch.ones(1, 2)
                w[p + "b.weight"] = torch.ones(1, 1)
        x = torch.tensor([[1.0, 1.0], [2.0, 2.0]], requires_grad=True)
        ys = list(project_ports(w, 0, [x] * 4, torch.ones(1, 2), 11))
        self.assertEqual(ys[0][0].item(), 6.0)
        self.assertEqual(ys[-1][9].item(), 40.0)
        self.assertEqual(ys[-1][10].item(), 8.0)
        sum(t.sum() for t in ys).backward()
        self.assertGreater(x.grad.abs().sum().item(), 0.0)

    def test_cut(self):
        w = {
            f"l1l2_bridge.layers.0.c{d}_o.{k}.weight": torch.eye(3)
            for d in ("12", "21")
            for k in ("A", "B")
        }
        x = torch.arange(6.0).view(2, 1, 3)
        self.assertTrue(torch.equal(exchange(w, 0, "o", x), x.flip(0)))
        y = exchange(w, 0, "o", x, False)
        self.assertTrue(torch.equal(y[0], x[1]))
        self.assertEqual(y[1].abs().sum(), 0)

    def test_attention_and_packing(self):
        s = alibi(4, "cpu")
        self.assertTrue(s[:, 0, 1:].isneginf().all())
        self.assertTrue(s.diagonal(dim1=1, dim2=2).eq(0).all())
        self.assertEqual(
            blocks(torch.arange(4)[:, None]).tolist(), [[0, 1, 2], [3, 3, 3]]
        )

    def test_plan(self):
        class Tokens:
            def encode(self, text, **kwargs):
                return type("Codes", (), {"ids": [1, 2]})()

            def decode(self, codes, **kwargs):
                return str(codes)

        events = []

        def fake(a, b, *args, **kwargs):
            events.append((a, b, kwargs["enable_12"]))
            logits = torch.zeros(2, 1, END + 1)
            logits[0, 0, 3] = 5.0
            logits[1, 0, END] = 10.0
            return {"logits": logits, "gate": torch.zeros(1, 2), "state": ()}

        result = plan(
            fake, Tokens(), ([torch.zeros(2, 4)], []), mute_l1=True, cut_bridge=True
        )
        self.assertIsNone(result["text_nats"])
        self.assertEqual(result["text_tokens"], 1)
        self.assertTrue(all(e[0] == [-1] and not e[2] for e in events[1:]))
        result = plan(fake, Tokens(), ([torch.zeros(2, 4)], []), target="test")
        self.assertEqual(result["text_tokens"], 3)
        self.assertTrue(result["text_nats"] > 0)
