"""Frozen 27B language weights and causal primitives shared by the speech models.

Each layer is fetched on demand. Input gradients remain enabled even when the
weights are read-only. All public entry points take explicit local paths.
"""

import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .cli import InputError
from .shards import INDEX, load_index, read_indexed, read_shard


class LanguageWeights:
    """Read a groupwise 8-bit export or compatible dense HF safetensors shards."""

    def __init__(self, directory, device="cpu"):
        self.root = Path(directory)
        self._resident = {}
        self.device = torch.device(device)
        self.quantized = (self.root / "embed_norm_head.safetensors").is_file()
        if not self.quantized:
            index = self.root / INDEX
            if not index.exists() and not index.is_symlink():
                raise FileNotFoundError(
                    "Expected a local quantized export or a Hugging Face SafeTensors index"
                )
            self.files = load_index(self.root)
            self.prefix = next(
                (
                    p
                    for p in ("model.language_model.", "model.")
                    if p + "embed_tokens.weight" in self.files
                ),
                None,
            )
            if self.prefix is None:
                raise ValueError("Incompatible language embedding layout")

    def head(self, name):
        if name in self._resident:
            return self._resident[name]
        if name not in ("embed_tokens.weight", "norm.weight", "lm_head.weight"):
            raise KeyError(name)
        if self.quantized:
            return read_shard(
                self.root,
                "embed_norm_head.safetensors",
                keys=[name],
                device=self.device,
            )[name]
        key = name if name == "lm_head.weight" else self.prefix + name
        if key not in self.files:
            raise InputError("Missing language head in the weight map")
        tensor = read_shard(self.root, self.files[key], keys=[key], device=self.device)[
            key
        ]
        # The speech and EditX bridges exchange BF16 hidden states at both ends.
        if name in ("embed_tokens.weight", "lm_head.weight"):
            return tensor.bfloat16()
        return tensor

    def layer(self, index):
        if index in self._resident:
            return self._resident[index]
        if index not in range(64):
            raise IndexError(index)
        if self.quantized:
            return read_shard(
                self.root,
                f"layer_{index:02d}.safetensors",
                exclude=".alpha_t",
                device=self.device,
            )
        prefix = f"{self.prefix}layers.{index}."
        items = read_indexed(
            self.root, self.files, prefix, exclude=".alpha_t", device=self.device
        )
        return {k.removeprefix(prefix): w for k, w in items.items()}

    def preload(self, *, expand_quantized=False):
        """Retain all layers on device. Expansion materializes only the 8-bit profile."""
        if self._resident:
            raise RuntimeError("Weights are already resident")
        with torch.no_grad():
            for name in ("embed_tokens.weight", "lm_head.weight", "norm.weight"):
                self._resident[name] = self.head(name)
            for i in range(64):
                w = self.layer(i)
                if self.quantized and expand_quantized:
                    lut = levels(8, self.device)
                    for key in list(w):
                        if key.endswith(".c8"):
                            name = key[:-3]
                            codes = w.pop(key)
                            sc = w.pop(name + ".scale_fp16")
                            value = lut[codes.int()].reshape(
                                *sc.shape, 128
                            ) * sc.float().unsqueeze(-1)
                            w[name + ".rotated"] = value.reshape_as(codes).bfloat16()
                self._resident[i] = w
        return self


# Nested Lloyd-Max quantizers. The positive half of each coarse interval
# is subdivided so any lower precision code is a prefix of the 8-bit code.
_QUANTIZATION_TABLES = None


def _phi(x: float) -> float:
    return (
        0.0
        if not math.isfinite(x)
        else math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
    )


def _Phi(x: float) -> float:
    if x == float("inf"):
        return 1.0
    if x == float("-inf"):
        return 0.0
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _inv_Phi(p: float) -> float:
    if p <= 0.0:
        return float("-inf")
    if p >= 1.0:
        return float("inf")
    lo, hi = -12.0, 12.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if _Phi(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _lloyd_max_interval(
    lo: float, hi: float, n_levels: int, n_iter: int = 80
) -> Tuple[np.ndarray, np.ndarray]:
    p_lo, p_hi = _Phi(lo), _Phi(hi)
    edges = [
        _inv_Phi(p_lo + (i / n_levels) * (p_hi - p_lo)) for i in range(n_levels + 1)
    ]
    edges[0], edges[-1] = lo, hi
    centroids = [0.0] * n_levels
    for _ in range(n_iter):
        for i in range(n_levels):
            a, b = edges[i], edges[i + 1]
            pa, pb = _Phi(a), _Phi(b)
            centroids[i] = (_phi(a) - _phi(b)) / max(pb - pa, 1e-15)
        for i in range(1, n_levels):
            edges[i] = 0.5 * (centroids[i - 1] + centroids[i])
    return np.asarray(centroids, dtype=np.float64), np.asarray(edges, dtype=np.float64)


def build_quantization_tables() -> Dict[str, np.ndarray]:
    global _QUANTIZATION_TABLES
    if _QUANTIZATION_TABLES is not None:
        return _QUANTIZATION_TABLES
    c2_pos, e2_pos = _lloyd_max_interval(0.0, float("inf"), 2)
    t1 = float(e2_pos[1])
    c3_lo, e3_lo = _lloyd_max_interval(0.0, t1, 2)
    c3_hi, e3_hi = _lloyd_max_interval(t1, float("inf"), 2)
    c3_pos = np.concatenate([c3_lo, c3_hi])
    e3_pos = np.array(
        [0.0, float(e3_lo[1]), t1, float(e3_hi[1]), float("inf")], dtype=np.float64
    )

    c4_parts, e4_list = [], [0.0]
    for i in range(4):
        ci, ei = _lloyd_max_interval(float(e3_pos[i]), float(e3_pos[i + 1]), 2)
        c4_parts.append(ci)
        e4_list.extend([float(ei[1]), float(e3_pos[i + 1])])
    c4_pos = np.concatenate(c4_parts)
    e4_pos = np.asarray(e4_list, dtype=np.float64)

    c8_parts, e8_list = [], [0.0]
    for i in range(8):
        ci, ei = _lloyd_max_interval(float(e4_pos[i]), float(e4_pos[i + 1]), 16)
        c8_parts.append(ci)
        e8_list.extend([float(v) for v in ei[1:]])
    c8_pos = np.concatenate(c8_parts)
    e8_pos = np.asarray(e8_list, dtype=np.float64)

    L2 = np.concatenate([-c2_pos[::-1], c2_pos]).astype(np.float32)
    L3 = np.concatenate([-c3_pos[::-1], c3_pos]).astype(np.float32)
    L4 = np.concatenate([-c4_pos[::-1], c4_pos]).astype(np.float32)
    L8 = np.concatenate([-c8_pos[::-1], c8_pos]).astype(np.float32)
    T8_pos = e8_pos[1:-1]
    T8 = np.concatenate([-T8_pos[::-1], [0.0], T8_pos]).astype(np.float32)
    _QUANTIZATION_TABLES = {"L2": L2, "L3": L3, "L4": L4, "L8": L8, "T8": T8}
    return _QUANTIZATION_TABLES


def levels(bits, device):
    if bits not in (2, 3, 4, 8):
        raise ValueError("Expected a 2, 3, 4 or 8 bit profile")
    return torch.as_tensor(build_quantization_tables()[f"L{bits}"], device=device)


def thresholds(device):
    return torch.as_tensor(build_quantization_tables()["T8"], device=device)


def rotate(x, signs):
    """Blockwise normalized Walsh-Hadamard rotation with input sign flips."""
    if x.shape[-1] % 128 or signs.numel() != x.shape[-1]:
        raise ValueError("Rotation requires 128-wide blocks and one sign per channel")
    y = x.float() * signs.reshape(-1).float()
    for width in (1, 2, 4, 8, 16, 32, 64):
        lo, hi = y.reshape(-1, 2, width).unbind(1)
        y = torch.stack((lo + hi, lo - hi), dim=1)
    return (y.reshape_as(x) * 128**-0.5).to(x.dtype)


def projection(layer_dict, name, x, bits=8):
    """Frozen linear projection. The caller selects the bit floor per port."""
    if name + ".weight" in layer_dict:
        return F.linear(x, layer_dict[name + ".weight"].to(x.dtype))
    key = "su_in"
    if name in ("linear_attn.out_proj", "self_attn.o_proj"):
        key = "su_out"
    elif name.startswith("mlp."):
        key = "su_dn" if name == "mlp.down_proj" else "su_mlp"
    z = rotate(x, layer_dict[key])
    if name + ".rotated" in layer_dict:
        if bits != 8:
            raise ValueError("Expanded weights only support 8-bit inference")
        return F.linear(z, layer_dict[name + ".rotated"].to(x.dtype))
    c = layer_dict[name + ".c8"]
    scale = layer_dict[name + ".scale_fp16"]
    lut = levels(bits, x.device)
    # Limit temporary index storage while decoding large FFN matrices.
    result = []
    for codes, sc in zip(c.split(2048), scale.split(2048)):
        ids = codes.to(torch.int32) >> (8 - bits)
        w = lut[ids].view(*sc.shape, 128) * sc.float().unsqueeze(-1)
        result.append(F.linear(z, w.reshape_as(codes).to(x.dtype)))
    return torch.cat(result, dim=-1)


def rms(x, weight, offset=0.0, eps=1e-6):
    xf = x.float()
    return (
        xf
        * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
        * (weight.float() + offset)
    ).to(x.dtype)


def rope(x, start, rot_dim, theta):
    """Partial rotary embedding with split-half layout on [B,T,H,D]."""
    inv = theta ** (
        -torch.arange(0, rot_dim, 2, device=x.device, dtype=torch.float32) / rot_dim
    )
    pos = torch.arange(start, start + x.size(1), device=x.device)
    angles = (pos[:, None] * inv)[None, :, None, :]
    c, s = angles.cos(), angles.sin()
    a, b = x[..., :rot_dim].float().chunk(2, -1)
    return torch.cat(
        ((a * c - b * s).to(x.dtype), (b * c + a * s).to(x.dtype), x[..., rot_dim:]), -1
    )


def attention(q, k, v, state=None, window=None):
    """GQA with an explicit offset mask for multi-token cached decoding."""
    start = 0
    if state is not None:
        start = state[0].size(1)
        k, v = torch.cat((state[0], k), 1), torch.cat((state[1], v), 1)
    rep = q.size(2) // k.size(2)
    pos = torch.arange(k.size(1), device=q.device)
    diff = pos[start:, None] - pos[None, :]
    mask = diff >= 0
    if window is not None:
        mask = mask & (diff < window)
    y = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2).repeat_interleave(rep, 1),
        v.transpose(1, 2).repeat_interleave(rep, 1),
        attn_mask=mask,
    )
    return y.transpose(1, 2), (k, v)


def fa(q, k, v, q_norm, k_norm, state=None, rot_dim=64, theta=1e7):
    """Gated full attention. The two halves of each head encode query and gate."""
    b, t, _ = q.shape
    d = q_norm.numel()
    query, gate = q.reshape(b, t, -1, 2 * d).chunk(2, -1)
    start = 0 if state is None else state[0].size(1)
    query = rope(rms(query, q_norm, 1), start, rot_dim, theta)
    key = rope(rms(k.reshape(b, t, -1, d), k_norm, 1), start, rot_dim, theta)
    out, state = attention(query, key, v.reshape(b, t, -1, d), state)
    return (out * gate.sigmoid()).flatten(2), state


def gdn(qkv, z, a, b, conv, dt_bias, A_log, norm_weight, state=None):
    """Causal depthwise convolution followed by the gated delta rule."""
    batch, t, c = qkv.shape
    dim = norm_weight.numel()
    heads = z.shape[-1] // dim
    dk = (c - z.shape[-1]) // 2
    past_len = conv.shape[-1] - 1
    if state is None:
        past = qkv.new_zeros((batch, c, past_len))
        mem = torch.zeros(
            (batch, heads, dim, dim), device=qkv.device, dtype=torch.float32
        )
    else:
        past, mem = state
    full = torch.cat((past, qkv.transpose(1, 2)), dim=-1)
    filt = conv.float().reshape(c, -1)
    # Depthwise convolution written as taps for CPU and accelerator portability.
    raw = sum(
        full[:, :, i : i + t].float() * w[None, :, None]
        for i, w in enumerate(filt.unbind(1))
    )
    q, k, v = (
        F.silu(raw).to(qkv.dtype).transpose(1, 2).split((dk, dk, heads * dim), dim=-1)
    )

    def expand(x):
        x = x.reshape(batch, t, -1, dim).float()
        y = x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)
        return y.repeat_interleave(heads // x.size(2), 2)

    q, k = expand(q) * dim**-0.5, expand(k)
    v = v.reshape(batch, t, heads, dim).float()
    decay = (-A_log.float().exp() * F.softplus(a.float() + dt_bias.float())).exp()
    beta = b.float().sigmoid()
    ys = []
    for i in range(t):
        mem = mem * decay[:, i, :, None, None]
        key = k[:, i].unsqueeze(-1)
        update = (v[:, i] - (mem * key).sum(-2)) * beta[:, i, :, None]
        mem = mem + key * update.unsqueeze(-2)
        ys.append((mem * q[:, i].unsqueeze(-1)).sum(-2))
    y = torch.stack(ys, 1).to(qkv.dtype).float()
    y = rms(y, norm_weight) * F.silu(z.view_as(y).float())
    return y.flatten(2).to(qkv.dtype), (full[:, :, t:].contiguous(), mem)
