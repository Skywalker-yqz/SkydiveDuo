"""Weight-shared speech / language layers for a single stream pair or a duplex pair."""

from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from .rotation_seeds import ROTATION_SEEDS
from ..backbone import LanguageWeights, fa, gdn, levels, projection, rotate, thresholds


def normalize(x, weight):
    value = x.float()
    scale = (value.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt()
    return (value * scale * (1 + weight.float())).to(x.dtype)


def cross(weights, name, source, count=1):
    """CrossLink shares the bottleneck among all output projections in a group."""
    hidden = F.linear(source, weights[name + ".A.weight"].to(source.dtype))
    if count == 1:
        return F.linear(hidden, weights[name + ".B.weight"].to(source.dtype))
    return tuple(
        F.linear(hidden, weights[f"{name}.B_list.{i}.weight"].to(source.dtype))
        for i in range(count)
    )


def _signs(layer, name, width, device):
    seed = ROTATION_SEEDS[layer][name]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    bits = torch.randint(2, (width,), generator=rng, dtype=torch.int8, device="cpu")
    return (2 * bits - 1).to(device)


def _quantize(latent, bits):
    """Project S master weights onto the nested codebook, in groups of 128."""
    groups = latent.float().reshape(-1, 128)
    scale = groups.square().mean(-1, keepdim=True).clamp_min(1e-16).sqrt()
    codes = torch.bucketize(
        groups * scale.reciprocal(), thresholds(latent.device), right=True
    )
    table = levels(bits, latent.device)
    return (table[codes >> (8 - bits)] * scale).reshape_as(latent).bfloat16()


class SpeechLayer:
    """A shared transformer layer. L1/L2 and S1/S2 occupy separate batch rows."""

    def __init__(self, index, path, device, speech_bits, language_bits, duplex):
        self.duplex = duplex
        self.language_bits = language_bits
        self.weights = {}
        self.signs = {}
        for key, tensor in load_file(str(path), device=str(device)).items():
            if duplex:
                key = key.removeprefix("s_sym.")
            if key.endswith(".w_latent"):
                tag = key.removesuffix(".w_latent")
                self.signs[tag] = _signs(index, tag, tensor.size(1), tensor.device)
                tensor = _quantize(tensor, speech_bits)
            self.weights[key] = tensor

    def speech(self, name, x):
        rotated = rotate(x, self.signs[name])
        return F.linear(rotated, self.weights[name + ".w_latent"])

    def __call__(
        self, base, language, speech, state, mask, directions, text_mode=False
    ):
        w = self.weights
        bits = 8 if text_mode else self.language_bits
        past_l, past_s = state if state is not None else (None, None)

        def exchange(x):
            # directions are (L1 -> L2, L2 -> L1). No KV is exchanged.
            l1, l2 = x.chunk(2)
            send, receive = directions
            return torch.cat((l2 * receive, l1 * send))

        def residual(h_l, h_s, y_l, y_s, tag, base_name, link_name):
            projected = projection(base, base_name, y_l, bits if tag == "down" else 8)
            side = cross(w, tag + "_s2l", y_s)
            adapter = cross(w, tag + "_ll_alora", y_l)
            if self.duplex:
                h_l = (
                    h_l
                    + projected
                    + mask * (side + adapter)
                    + cross(w, link_name, exchange(y_l))
                )
            else:
                h_l = h_l + projected + mask * side + mask * adapter
            h_s = h_s + self.speech(tag + "_ss", y_s) + cross(w, tag + "_l2s", y_l)
            return h_l, h_s

        nl = normalize(language, base["input_layernorm.weight"])
        ns = normalize(speech, w["in_norm_S"])
        if "q_norm_S" in w:
            l_delta = cross(w, "attn_qkv_s2l", ns, 3)
            s_delta = cross(w, "attn_qkv_l2s", nl, 3)
            l_inputs = [
                projection(base, f"self_attn.{tag}_proj", nl, bits) + mask * delta
                for tag, delta in zip("qkv", l_delta)
            ]
            s_inputs = [
                self.speech(tag + "_ss", ns) + delta
                for tag, delta in zip("qkv", s_delta)
            ]
            y_l, next_l = fa(
                *l_inputs,
                base["self_attn.q_norm.weight"],
                base["self_attn.k_norm.weight"],
                past_l,
            )
            y_s, next_s = fa(*s_inputs, w["q_norm_S"], w["k_norm_S"], past_s)
            tag, base_name = "o", "self_attn.o_proj"
        else:
            l_delta = cross(w, "gdn_qkvz_s2l", ns, 2)
            s_delta = cross(w, "gdn_qkvz_l2s", nl, 2)
            l_inputs = [
                projection(base, f"linear_attn.in_proj_{tag}", nl, bits) + mask * delta
                for tag, delta in zip(("qkv", "z"), l_delta)
            ]
            s_inputs = [
                self.speech(f"gdn_{tag}_ss", ns) + delta
                for tag, delta in zip(("qkv", "z"), s_delta)
            ]
            for gate in ("a", "b"):
                gate_l = projection(base, f"linear_attn.in_proj_{gate}", nl, 8)
                l_inputs.append(
                    gate_l.float()
                    + mask * F.linear(ns.float(), w[f"gdn_{gate}_s2l.weight"].float())
                )
                gate_s = F.linear(ns.float(), w[f"gdn_{gate}_ss.weight"].float())
                s_inputs.append(
                    gate_s + F.linear(nl.float(), w[f"gdn_{gate}_l2s.weight"].float())
                )
            y_l, next_l = gdn(
                *l_inputs,
                base["linear_attn.conv1d.weight"],
                base["linear_attn.dt_bias"],
                base["linear_attn.A_log"],
                base["linear_attn.norm.weight"],
                past_l,
            )
            y_s, next_s = gdn(
                *s_inputs,
                w["conv1d_w_S"],
                w["dt_bias_S"],
                w["A_log_S"],
                w["gdn_norm_S"],
                past_s,
            )
            tag, base_name = "gdn_o", "linear_attn.out_proj"

        language, speech = residual(
            language, speech, y_l, y_s, tag, base_name, "c_sym_o"
        )
        nl = normalize(language, base["post_attention_layernorm.weight"])
        ns = normalize(speech, w["post_norm_S"])
        l_delta = cross(w, "ffn_gu_s2l", ns, 2)
        s_delta = cross(w, "ffn_gu_l2s", nl, 2)
        coupled = cross(w, "c_sym_ffn_gu", exchange(nl), 2) if self.duplex else (0, 0)
        gl, ul = [
            projection(base, f"mlp.{name}_proj", nl, bits) + mask * delta + extra
            for name, delta, extra in zip(("gate", "up"), l_delta, coupled)
        ]
        gs, us = [
            self.speech(name, ns) + delta
            for name, delta in zip(("gate_ss", "up_ss"), s_delta)
        ]
        language, speech = residual(
            language,
            speech,
            F.silu(gl) * ul,
            F.silu(gs) * us,
            "down",
            "mlp.down_proj",
            "c_sym_ffn_down",
        )
        return language, speech, (next_l, next_s)


class SpeechStack:
    """Functional state input/output allows several sessions to share one set of weights."""

    def __init__(self, directory, parent, device, speech_bits, language_bits, duplex):
        if speech_bits not in (2, 8) or language_bits not in (2, 8):
            raise ValueError("The available profiles use 2 or 8 bits")
        self.device = torch.device(device)
        self.base = LanguageWeights(parent, device)
        self.directory = Path(directory)
        stem = "four_tower_layer" if duplex else "s_layer"
        paths = [self.directory / f"{stem}_{i:02d}.safetensors" for i in range(64)]
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
        self.w = load_file(
            str(self.directory / "interfaces.safetensors"), device=str(device)
        )
        self.layers = [
            SpeechLayer(i, path, device, speech_bits, language_bits, duplex)
            for i, path in enumerate(paths)
        ]
        self.duplex = duplex

    def cache_parent(self):
        """Keep language tensors on the target device across forwards, loaded on first use."""
        if not hasattr(self.base.layer, "cache_info"):
            self.base.layer = lru_cache(maxsize=64)(self.base.layer)
            self.base.head = lru_cache(maxsize=3)(self.base.head)
        return self

    def run(
        self,
        language,
        speech,
        state=None,
        mask=1,
        directions=(True, True),
        text_mode=False,
    ):
        if state is None:
            state = [None] * len(self.layers)
        if len(state) != len(self.layers):
            raise ValueError("State depth does not match the model")
        if language.shape[:2] != speech.shape[:2] or language.size(1) == 0:
            raise ValueError("All streams must have the same nonzero length")
        next_state = []
        for i, layer in enumerate(self.layers):
            language, speech, cache = layer(
                self.base.layer(i),
                language,
                speech,
                state[i],
                mask,
                directions,
                text_mode,
            )
            next_state.append(cache)
        nl = normalize(language, self.base.head("norm.weight"))
        ns = normalize(
            speech, self.w["final_norm_S2" if self.duplex else "final_norm_S"]
        )
        return nl, ns, tuple(next_state)

    def project(self, name, features):
        w = self.w
        weight = w[name + ".weight"]
        return F.linear(features.to(weight.dtype), weight, w.get(name + ".bias"))

    def feature(self, name, features):
        w = self.w
        x = F.layer_norm(
            features.float(),
            (features.shape[-1],),
            w[name + "_norm.weight"],
            w[name + "_norm.bias"],
        )
        return F.silu(self.project(name + "_proj_1", x))

    def text_logits(self, hidden):
        return F.linear(hidden, self.base.head("lm_head.weight")).float()
