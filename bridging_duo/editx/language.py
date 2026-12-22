"""Shared language path for the five-stream experiment."""

from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors import safe_open
from ..backbone import projection, fa, gdn

VOICE = ("link_L2_V.", "link_CAM_V.", "cam_out_", "eos_t_", "eos_v_", "gate_t_")


def bridge_weights(directory, device="cpu", voice=True):
    """Materialize one stage at a time. The two stages share slot embeddings."""
    with safe_open(Path(directory) / "model.safetensors", framework="pt") as src:
        if len(src.keys()) != 2035:
            raise ValueError(
                "Expected the merged five-stream checkpoint with 2035 tensors"
            )
        return {
            k: src.get_tensor(k).to(device=device, dtype=torch.bfloat16)
            for k in src.keys()
            if k in ("neutral_emb_L", "audio_cont_emb_L")
            or k.startswith(VOICE) == voice
        }


def embedding(weights, bridges, ids):
    ids = torch.as_tensor(ids, device=weights.device, dtype=torch.long)
    if ids.min() < -2:
        raise ValueError(
            "Only -1 (listen) and -2 (continue) are defined for negative slots"
        )
    h = F.embedding(ids.clamp_min(0), weights.head("embed_tokens.weight"))
    for i, name in ((-1, "neutral_emb_L"), (-2, "audio_cont_emb_L")):
        h = torch.where((ids == i).unsqueeze(-1), bridges[name], h)
    return h


def mlp(w, prefix, x, suffix=""):
    x = x.float()
    for i in (1, 2):
        key = f"{prefix}_fc{i}{suffix}"
        bias = w.get(key + ".bias")
        x = F.linear(
            x, w[key + ".weight"].float(), None if bias is None else bias.float()
        )
        if i == 1:
            x = F.silu(x)
    return x


def mixer(w, x, qkv_delta=None, state=None):
    """Compute the native mixer and expose its pre-output activation."""
    if "self_attn.q_norm.weight" in w:
        q, k, v = [projection(w, f"self_attn.{p}_proj", x) for p in "qkv"]
        if qkv_delta is not None:
            dq, dk, dv = qkv_delta.split((6144, 1024, 1024), -1)
            query, gate = q.unflatten(-1, (24, 512)).chunk(2, -1)
            q = torch.cat((query + dq.unflatten(-1, (24, 256)), gate), -1).flatten(-2)
            k, v = k + dk, v + dv
        a, state = fa(
            q, k, v, w["self_attn.q_norm.weight"], w["self_attn.k_norm.weight"], state
        )
        out_name = "self_attn.o_proj"
    else:
        args = [
            projection(w, "linear_attn.in_proj_" + k, x) for k in ("qkv", "z", "a", "b")
        ]
        args += [
            w["linear_attn." + k]
            for k in ("conv1d.weight", "dt_bias", "A_log", "norm.weight")
        ]
        a, state = gdn(*args, state)
        out_name = "linear_attn.out_proj"
    return projection(w, out_name, a), a, state
