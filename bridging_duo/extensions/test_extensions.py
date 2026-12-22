"""Synthetic CPU checks for the two extensions, with no checkpoints or downloads."""

import unittest

import torch
from torch import nn

from bridging_duo.extensions.vision import (
    SegDepthBridgeLayer,
    TowerShape,
    ViTToVProjector,
    frame_positions,
)
from bridging_duo.extensions.world_policy import (
    WorldPolicyBridge,
    pool_world,
    sample_actions,
)


class VisionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.layer = SegDepthBridgeLayer(
            TowerShape(16, 24, 4, 2),
            TowerShape(8, 12, 2, 1),
            head_dim=8,
            rot_dim=6,
            rank=4,
        )
        self.pos = frame_positions(2, height=1, width=3)
        self.v = torch.randn(2, 2, 2, 4, 8, requires_grad=True)
        self.l = torch.zeros(2, 2, 2, 4, 16)

    def test_projector_and_grid(self):
        y = ViTToVProjector(12, 8)(torch.randn(2, 3, 12))
        self.assertEqual(y.shape, (2, 3, 8))
        self.assertEqual(
            self.pos[:, :5].tolist(),
            [[0, 1, 1, 1, 4], [0, 1, 1, 1, 4], [0, 1, 2, 3, 4]],
        )
        self.assertEqual(frame_positions(1).shape, (3, 290))

    def test_causality_and_stream_isolation(self):
        # The first depth block can only read earlier segmentation through L.
        for read_vision in (True, False):
            _, out = self.layer(self.l, self.v, self.pos, read_vision=read_vision)
            (grad,) = torch.autograd.grad(out[0, 0, 1, 1].sum(), self.v)
            self.assertEqual(bool(grad[0, 0, 0].any()), read_vision)
            self.assertTrue(grad[0, 0, 1, :2].any())
            self.assertFalse(grad[0, 0, 1, 2:].any())  # later tokens
            self.assertFalse(grad[0, 1].any())  # next frame
            self.assertFalse(grad[1].any())  # different clip

    def test_frozen_language_allows_gradients(self):
        out, _ = self.layer(self.l, self.v, self.pos)
        out.sum().backward()
        self.assertTrue(self.v.grad.any())
        self.assertTrue(self.layer.v2l.qkv.A.weight.grad.any())
        self.assertTrue(all(p.grad is None for p in self.layer.language.parameters()))


class WorldTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.world = pool_world(
            torch.randn(2, 3, 6, requires_grad=True),
            torch.randn(2, 2 * 256, 6),
            torch.stack([torch.zeros(2, 16, 32, 32), torch.ones(2, 16, 32, 32)], dim=2),
        )
        self.model = WorldPolicyBridge(
            depth=2,
            expert_dim=12,
            d_p=8,
            ffn_dim=16,
            heads=2,
            world_dim=6,
            t_lat=2,
            num_bridge_slots=3,
            action_horizon=4,
        )
        self.layers = nn.ModuleList(
            [nn.Linear(12, 12) for _ in range(2)]
        ).requires_grad_(False)
        self.x = torch.randn(2, 4, 12)
        self.inputs = (
            self.x,
            lambda i, x: self.layers[i](x),
            torch.randn(2, 4, 32),
            torch.tensor([0.1, 0.7]),
            torch.randn(2, 8),
        )

    def test_parameters(self):
        # The full-size default configuration can be checked without allocating it.
        with torch.device("meta"):
            model = WorldPolicyBridge()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 128_800_272)

    def test_pool_and_initial_identity(self):
        self.assertFalse(self.world["w_bridge"].requires_grad)
        self.assertTrue((self.world["w_lat_delta"] == 1).all())
        self.assertEqual(self.model.world_enc(self.world).shape, (2, 51, 8))
        out = self.model(*self.inputs, self.world)
        native = self.layers[1](self.layers[0](self.x))
        self.assertTrue(torch.equal(out, native))
        out.sum().backward()
        self.assertTrue(self.model.p_blocks[0].b_pe.weight.grad.any())
        self.assertTrue(all(p.grad is None for p in self.layers.parameters()))

    def test_masked_world_is_invariant(self):
        # Open the write ports to test the mask independently of initialization.
        for block in self.model.p_blocks:
            nn.init.normal_(block.b_pe.weight, std=0.2)
        valid = torch.tensor([False, True])
        swapped = {k: v.flip(0) for k, v in self.world.items()}
        out = self.model(*self.inputs, self.world, valid)
        other = self.model(*self.inputs, swapped, valid)
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.equal(out[0], other[0]))
        self.assertFalse(torch.allclose(out[1], other[1]))

    def test_guided_euler(self):
        def velocity(x, time, valid):
            return torch.ones_like(x) * (1.0 + valid[:, None, None])

        noise = torch.zeros(2, 4, 32)
        out = sample_actions(velocity, noise, guidance=1.5)
        torch.testing.assert_close(out, torch.full_like(noise, -2.5))


if __name__ == "__main__":
    unittest.main()
