"""Listener A, dual histories L1/L2 and their cross-stream projections."""

import torch
import torch.nn.functional as F

from ..backbone import LanguageWeights, attention, projection, rms, rope
from .language import bridge_weights, embedding, mixer, mlp


def pair(w, prefix, x):
    return F.linear(F.linear(x, w[prefix + ".a.weight"]), w[prefix + ".b.weight"])


def exchange(w, layer, key, x, enable_12=True, enable_21=True):
    """Two directed ports. Both read the unmodified source states."""
    out = []
    for direction, source, enabled in (
        ("21", x[1], enable_21),
        ("12", x[0], enable_12),
    ):
        p = f"l1l2_bridge.layers.{layer}.c{direction}_{key}."
        z = F.linear(source, w[p + "A.weight"])
        if key == "ffn_gu":
            y = torch.cat(
                [F.linear(z, w[p + f"B_list.{j}.weight"]) for j in range(2)], -1
            )
        else:
            y = F.linear(z, w[p + "B.weight"])
        out.append(y if enabled else torch.zeros_like(y))
    return torch.stack(out)


def to_listener(w, index, key, x, r):
    y = pair(w, f"link_A_L1.{index}.b2s_{key}.port", x[0:1])
    if r is not None:
        y = y + pair(w, f"link_R_A.{index}.b2s_{key}.port", r)
    return y


def from_listener(w, index, key, x):
    y = pair(w, f"link_A_L1.{index}.s2b_{key}", x)
    return torch.cat((y, torch.zeros_like(y)), 0)


def side_attention(w, p, n, deltas, state):
    q, k, v = [
        F.linear(n, w[p + key + "_proj.weight"]) + delta
        for key, delta in zip("qkv", deltas.split((2304, 768, 768), -1))
    ]
    start = 0 if state is None else state[0].size(1)
    q = rope(rms(q.unflatten(-1, (18, 128)), w[p + "q_norm.weight"]), start, 64, 1e7)
    k = rope(rms(k.unflatten(-1, (6, 128)), w[p + "k_norm.weight"]), start, 64, 1e7)
    a, new = attention(q, k, v.unflatten(-1, (6, 128)), state, window=64)
    return a.flatten(-2), new


class Listener:
    """Single-conversation forward with explicit L1 and L2 IDs, each [slots]."""

    def __init__(self, checkpoint, language, device="cpu"):
        self.parent = LanguageWeights(language, device)
        self.w = bridge_weights(checkpoint, device, voice=False)
        self.device = device

    @torch.inference_mode()
    def __call__(
        self,
        l1,
        l2,
        recognition=None,
        slots=None,
        cam=None,
        state=None,
        enable_12=True,
        enable_21=True,
    ):
        """Use -1 for neutral slots. A fresh state starts a new conversation."""
        if len(l1) != len(l2) or not len(l1):
            raise ValueError("Provide synchronized, nonempty ID sequences")
        w = self.w
        x = embedding(self.parent, w, [list(l1), list(l2)])
        side = w["init_emb_A"].expand(1, len(l1), -1)

        def align(frames):
            y = frames.to(x)[idx.clamp_min(0)]
            return torch.where((idx >= 0)[:, None], y, 0.0).unsqueeze(0)

        if recognition is not None:
            taps, stations = recognition
            idx = torch.as_tensor(slots, device=x.device, dtype=torch.long)
            if idx.shape != (len(l1),) or idx.min() < -1 or idx.max() >= len(taps[0]):
                raise ValueError("Expected one source chunk index or -1 per slot")
            weights = w["r_stem_tap_logits"].softmax(0)
            stem = sum(t.to(x) * p for t, p in zip(taps, weights, strict=True))
            side = side + pair(w, "r_stem_tap_proj", align(stem))
            if cam is not None:
                norm = rms(cam.to(x), w["cam_in_norm_A.weight"])
                y = F.linear(norm, w["cam_in_fc1_A.weight"], w["cam_in_fc1_A.bias"])
                cam_input = F.linear(F.silu(y), w["cam_in_fc2_A.weight"])
            else:
                cam_input = w["cam_missing_emb_A"].expand(len(stem), -1)
            side = side + align(cam_input)
        elif slots is not None or cam is not None:
            raise ValueError("Audio slot maps and CAM require recognizer features")
        previous = state if state is not None else ([None] * 64, [None] * 16)
        next_l, next_a = [], []
        for i in range(64):
            layer = self.parent.layer(i)
            coupled = i % 4 == 3
            n = rms(x, layer["input_layernorm.weight"], 1)
            incoming = None
            if coupled:
                j = i // 4
                p = f"tower_A.{j}."
                acoustic = (
                    [None] * 4
                    if recognition is None
                    else [align(t) for t in stations[j]]
                )
                na = rms(side, w[p + "in_norm.weight"])
                incoming = from_listener(w, j, "qkv", na)
                d = to_listener(w, j, "qkv", n, acoustic[0])
                a, kv = side_attention(w, p, na, d, previous[1][j])
                next_a.append(kv)
            out, m, cache = mixer(layer, n, incoming, previous[0][i])
            next_l.append(cache)
            x = x + out + exchange(w, i, "o", m, enable_12, enable_21)
            if coupled:
                side = (
                    side
                    + F.linear(a, w[p + "o_proj.weight"])
                    + to_listener(w, j, "o", m, acoustic[1])
                )
                x = x + from_listener(w, j, "o", a)
            post = rms(x, layer["post_attention_layernorm.weight"], 1)
            gu = torch.cat(
                [projection(layer, f"mlp.{k}_proj", post) for k in ("gate", "up")], -1
            )
            gu = gu + exchange(w, i, "ffn_gu", post, enable_12, enable_21)
            if coupled:
                ns = rms(side, w[p + "post_norm.weight"])
                gs = torch.cat(
                    [F.linear(ns, w[p + k + "_proj.weight"]) for k in ("gate", "up")],
                    -1,
                )
                ga, ua = (gs + to_listener(w, j, "ffn_gu", post, acoustic[2])).chunk(
                    2, -1
                )
                mid_a = F.silu(ga) * ua
                gu = gu + from_listener(w, j, "ffn_gu", ns)
            g, u = gu.chunk(2, -1)
            mid = F.silu(g) * u
            x = (
                x
                + projection(layer, "mlp.down_proj", mid)
                + exchange(w, i, "ffn_down", mid, enable_12, enable_21)
            )
            if coupled:
                x = x + from_listener(w, j, "ffn_dn", mid_a)
                if j < 15:
                    side = (
                        side
                        + F.linear(mid_a, w[p + "down_proj.weight"])
                        + to_listener(w, j, "ffn_dn", mid, acoustic[3])
                    )
        h = rms(x, self.parent.head("norm.weight"), 1)
        s = rms(side[0], w["a_out_norm.weight"])
        return {
            "logits": F.linear(h, self.parent.head("lm_head.weight")).float(),
            "state": (next_l, next_a),
            "gate": mlp(w, "gate_a", s),
            "speaker": mlp(w, "sd_head", s, "_A"),
            "emotion": mlp(w, "ser_head", s, "_A"),
        }
