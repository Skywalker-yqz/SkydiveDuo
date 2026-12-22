import math
import unittest
import torch

from .metrics import AudioMetrics, joint_nll, validate_codes
from .__main__ import parse_row


class TestMetrics(unittest.TestCase):
    def test_uniform_with_prefix(self):
        metrics = AudioMetrics()
        metrics.add(torch.zeros(3, 74752), [1024, 1025, 5119], offset=2)
        metrics.add(torch.zeros(2, 74752), [0, 1023])
        result = metrics.summary(5)
        for key, w in (
            ("codec", 5120),
            ("linguistic", 1024),
            ("acoustic", 4096),
            ("full", 74752),
            ("joint", 5120 * math.e),
        ):
            self.assertAlmostEqual(result[key + "_nll"], math.log(w), places=5)
        self.assertEqual(result["tokens"], 5)
        self.assertAlmostEqual(result["top1"], 0.2)

    def test_joint_token_weighting(self):
        value = joint_nll(2 * math.log(2), 8 * math.log(2), 5)
        self.assertAlmostEqual(value, math.log(4))
        self.assertAlmostEqual(math.exp(value), 4.0)

    def test_plan_sources(self):
        row = {"text": "hello", "codes": [3, 4, 1056]}
        for source in (
            {"text_nats": 1.5},
            {"wav": "input.wav", "history": [["a", "b"]]},
        ):
            codes, start, prompt = parse_row({**row, **source}, joint=True)
            self.assertEqual(
                (codes, start, prompt), (row["codes"], 0, {"text": "hello"})
            )
        for extra in (
            {"text_nats": 1, "wav": "input.wav"},
            {"wav": "input.wav", "history": ["a", "b"]},
            {"text_nats": 1, "prefix_length": 1},
            {"text_nats": 1, "include_text": "false"},
            {"text_nats": True},
        ):
            with self.assertRaises(ValueError):
                parse_row({**row, **extra}, joint=True)

    def test_bad_rows(self):
        with self.assertRaises(ValueError):
            parse_row({"codes": [1], "text": "a", "text_nats": 3.0})
        with self.assertRaises(ValueError):
            parse_row({"codes": [1]}, joint=True)
        for bad in ([], [1024], [1, 2, 3], [0, 1, 5120], [True]):
            with self.assertRaises(ValueError):
                validate_codes(bad)
        with self.assertRaises(ValueError):
            AudioMetrics().add(torch.zeros(1, 5120), [0, 0])
        with self.assertRaises(ValueError):
            joint_nll(1, 1, 0)
