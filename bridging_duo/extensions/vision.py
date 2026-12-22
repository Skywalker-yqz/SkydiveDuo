"""Dense PyTorch ports of the visual input projector and a Seg ↔ L ↔ Depth layer."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _rms(x: Tensor, scale: Tensor) -> Tensor:
    xf = x.float()
    norm = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6)
    return (norm * scale.float()).to(x.dtype)


class ViTToVProjector(nn.Module):
    """Map features from a frozen ViT into V. Language slots stay separate."""

    def __init__(self, d_vit=5120, d_v=1536):
        super().__init__()
        self.norm_w = nn.Parameter(torch.ones(d_vit))
        self.proj_1 = nn.Linear(d_vit, d_v)
        self.proj_2 = nn.Linear(d_v, d_v)
        self.vis_slot_V = nn.Parameter(torch.zeros(d_v))
        nn.init.normal_(self.proj_1.weight, std=d_vit**-0.5)
        nn.init.zeros_(self.proj_1.bias)
        nn.init.normal_(self.proj_2.weight, std=0.04 * d_v**-0.5)
        nn.init.zeros_(self.proj_2.bias)

    def forward(self, vit_feats: Tensor) -> Tensor:
        x = _rms(vit_feats.float(), self.norm_w).to(self.proj_1.weight.dtype)
        return self.proj_2(F.gelu(self.proj_1(x), approximate="tanh")) + self.vis_slot_V


def frame_positions(frames: int, height=9, width=16, *, device=None) -> Tensor:
    """Interleave segmentation and depth blocks. Each begins with a start token."""
    if min(frames, height, width) <= 0:
        raise ValueError("Expected positive frame and grid sizes")
    offset = torch.arange(2 * frames, device=device) * (max(height, width) + 1)
    index = torch.arange(height * width, device=device)
    coords = torch.stack((torch.zeros_like(index), index // width, index % width))
    # Start token at offset along all three axes, then row-major grid tokens.
    coords = F.pad(coords + 1, (1, 0))
    return (offset[None, :, None] + coords[:, None, :]).flatten(1)


def _rotate(x: Tensor, positions: Tensor, rot_dim: int) -> Tensor:
    """Partial split-half RoPE with (time, row, column) interleaved by frequency."""
    i = torch.arange(rot_dim // 2, device=x.device)
    freq = 1e7 ** (-2 * i.float() / rot_dim)
    phase = (positions[i % 3].T * freq)[None, :, None, :]
    c, s = phase.cos(), phase.sin()
    left, right = x[..., :rot_dim].float().chunk(2, dim=-1)
    rotated = torch.cat((left * c - right * s, left * s + right * c), dim=-1)
    return torch.cat((rotated.to(x.dtype), x[..., rot_dim:]), dim=-1)


@dataclass(frozen=True)
class TowerShape:
    width: int
    ffn: int
    queries: int
    kv: int


class _Cross(nn.Module):
    """Share the bottleneck across outputs, with one expansion per destination."""

    def __init__(self, width, outputs, rank, std):
        super().__init__()
        self.A = nn.Linear(width, rank, bias=False)
        self.B = nn.ModuleList(nn.Linear(rank, out, bias=False) for out in outputs)
        nn.init.normal_(self.A.weight, std=width**-0.5)
        for projection in self.B:
            nn.init.normal_(projection.weight, std=std / math.sqrt(rank))

    def forward(self, x):
        z = self.A(x)
        return tuple(projection(z) for projection in self.B)


class _Links(nn.Module):
    def __init__(self, src, dst, head_dim, rank, to_language):
        super().__init__()
        std = 0.002 if to_language else 0.02
        out_std = 0.0 if to_language else std
        kv = dst.kv * head_dim
        self.qkv = _Cross(src.width, (2 * dst.queries * head_dim, kv, kv), rank, std)
        self.out = _Cross(src.queries * head_dim, (dst.width,), rank, out_std)
        self.gate_up = _Cross(src.width, (dst.ffn, dst.ffn), rank, std)
        self.down = _Cross(src.ffn, (dst.width,), rank, out_std)


class _Tower(nn.Module):
    def __init__(self, shape: TowerShape, head_dim: int, rot_dim: int):
        super().__init__()
        if min(shape.queries, shape.kv) < 1 or shape.queries % shape.kv:
            raise ValueError("Expected an integer number of query heads per KV head")
        self.head_dim = head_dim
        self.rot_dim = rot_dim
        self.repeats = shape.queries // shape.kv
        # The language and visual towers both use a unit-offset RMS scale.
        self.in_norm = nn.Parameter(torch.zeros(shape.width))
        self.post_norm = nn.Parameter(torch.zeros(shape.width))
        self.q_norm = nn.Parameter(torch.zeros(head_dim))
        self.k_norm = nn.Parameter(torch.zeros(head_dim))
        self.q = nn.Linear(shape.width, 2 * shape.queries * head_dim, bias=False)
        self.k = nn.Linear(shape.width, shape.kv * head_dim, bias=False)
        self.v = nn.Linear(shape.width, shape.kv * head_dim, bias=False)
        self.o = nn.Linear(shape.queries * head_dim, shape.width, bias=False)
        self.gate = nn.Linear(shape.width, shape.ffn, bias=False)
        self.up = nn.Linear(shape.width, shape.ffn, bias=False)
        self.down = nn.Linear(shape.ffn, shape.width, bias=False)

    def attention(self, x, delta, positions, frames, streams):
        b, length, _ = x.shape
        d = self.head_dim
        dq, dk, dv = delta
        q, gate = (self.q(x) + dq).view(b, length, -1, 2 * d).chunk(2, -1)
        k = (self.k(x) + dk).view(b, length, -1, d)
        v = (self.v(x) + dv).view(b, length, -1, d)
        q = _rotate(_rms(q, 1 + self.q_norm), positions, self.rot_dim)
        k = _rotate(_rms(k, 1 + self.k_norm), positions, self.rot_dim)

        def separate(t):
            # One attention sequence per (clip, stream). Rotary phases move with tokens.
            t = t.reshape(b, frames, streams, -1, t.shape[2], d).transpose(1, 2)
            return t.reshape(b * streams, length // streams, -1, d).transpose(1, 2)

        y = F.scaled_dot_product_attention(
            separate(q),
            separate(k).repeat_interleave(self.repeats, dim=1),
            separate(v).repeat_interleave(self.repeats, dim=1),
            is_causal=True,
        )
        y = y.transpose(1, 2).reshape(b, streams, frames, -1, gate.shape[2], d)
        y = y.transpose(1, 2).reshape_as(gate)
        return (y * gate.sigmoid()).flatten(2)

    def mlp(self, x, delta):
        dg, du = delta
        return F.silu(self.gate(x) + dg) * (self.up(x) + du)


class SegDepthBridgeLayer(nn.Module):
    """One paired full-attention block with a frozen language side and no visual LoRA.

    Both streams of V use the same weights. Only L attends to the joint sequence.
    Supply pretrained language parameters separately to replace the initial frozen
    random values. Dense linear maps keep this layer runnable on CPU.
    """

    def __init__(
        self,
        language: TowerShape,
        vision: TowerShape,
        *,
        head_dim: int,
        rot_dim: int,
        rank: int = 64,
    ):
        super().__init__()
        if not 0 < rot_dim <= head_dim or rot_dim % 2 or rank <= 0:
            raise ValueError(
                "Use a positive rank and an even rotary width within each head"
            )
        self.language = _Tower(language, head_dim, rot_dim).requires_grad_(False)
        self.vision = _Tower(vision, head_dim, rot_dim)
        self.l2v = _Links(language, vision, head_dim, rank, to_language=False)
        self.v2l = _Links(vision, language, head_dim, rank, to_language=True)

    def forward(
        self, language: Tensor, vision: Tensor, positions: Tensor, *, read_vision=True
    ) -> tuple[Tensor, Tensor]:
        """Both inputs are [batch, frames, 2, tokens_per_block, width]."""
        if (
            vision.ndim != 5
            or vision.shape[2] != 2
            or language.shape[:-1] != vision.shape[:-1]
            or positions.shape != (3, math.prod(vision.shape[1:4]))
        ):
            raise ValueError(
                "Expected aligned Seg/Depth blocks and [3, total_tokens] positions"
            )
        frames = vision.shape[1]
        l = language.flatten(1, 3)
        v = vision.flatten(1, 3)
        nl = _rms(l, 1 + self.language.in_norm)
        nv = _rms(v, 1 + self.vision.in_norm)
        dl = self.v2l.qkv(nv) if read_vision else (0, 0, 0)
        al = self.language.attention(nl, dl, positions, frames, streams=1)
        av = self.vision.attention(nv, self.l2v.qkv(nl), positions, frames, streams=2)
        l = l + (self.language.o(al) + (self.v2l.out(av)[0] if read_vision else 0))
        v = v + self.vision.o(av) + self.l2v.out(al)[0]
        nl = _rms(l, 1 + self.language.post_norm)
        nv = _rms(v, 1 + self.vision.post_norm)
        ml = self.language.mlp(nl, self.v2l.gate_up(nv) if read_vision else (0, 0))
        mv = self.vision.mlp(nv, self.l2v.gate_up(nl))
        l = l + (self.language.down(ml) + (self.v2l.down(mv)[0] if read_vision else 0))
        v = v + self.vision.down(mv) + self.l2v.down(ml)[0]
        return l.reshape_as(language), v.reshape_as(vision)
