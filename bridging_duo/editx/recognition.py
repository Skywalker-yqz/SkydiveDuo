"""Extract frozen R activations for the one-way R → A graph of Section 4.3."""

from pathlib import Path
import json

import torch
import torch.nn.functional as F

from ..backbone import attention, rms, rope
from ..shards import load_index, read_indexed


def blocks(x):
    """Pack chronological triples of 80 ms frames, repeating the final frame at the tail."""
    if x.ndim != 2 or len(x) == 0:
        raise ValueError("Expected a nonempty matrix of frame features")
    pad = (-len(x)) % 3
    return torch.cat((x, x[-1:].expand(pad, -1))).reshape((len(x) + 2) // 3, -1)


class Recognizer:
    """Load only the thinker weights required for the current layer."""

    def __init__(self, directory, device="cpu"):
        from tokenizers import Tokenizer

        self.root = Path(directory)
        self.device = device
        self.files = load_index(self.root)
        cfg = json.loads((self.root / "config.json").read_text())
        tc = cfg["thinker_config"]["text_config"]
        self.experts = cfg["expert_pruning"]["keep_ids"]
        self.topk = tc["num_experts_per_tok"]
        self.total = tc["num_experts"]
        self.normalize = tc.get("norm_topk_prob", True)
        self.tokenizer = Tokenizer.from_file(str(self.root / "tokenizer.json"))

    def read(self, prefix):
        items = read_indexed(
            self.root, self.files, prefix, device=self.device, dtype=torch.bfloat16
        )
        return {k.removeprefix(prefix): v for k, v in items.items()}

    def route(self, x, w, i):
        """Restore pruned router columns for top-k and accumulate in expert order."""
        retained = torch.tensor(self.experts[i], device=x.device)
        scores = F.linear(x, w["mlp.gate.weight"])
        original = scores.new_full((len(x), self.total), -torch.inf)
        original[:, retained] = scores
        probs, idx = original.float().softmax(-1).topk(self.topk)
        if self.normalize:
            probs = probs / probs.sum(-1, keepdim=True)
        mapping = torch.zeros(self.total, dtype=torch.long, device=x.device)
        mapping[retained] = torch.arange(len(retained), device=x.device)
        chosen = mapping[idx]
        out = torch.zeros_like(x)
        for e in sorted(chosen.unique().tolist()):
            rows, cols = torch.where(chosen == e)
            h = x[rows]
            p = f"mlp.experts.{e}."
            gate = F.linear(h, w[p + "gate_proj.weight"])
            up = F.linear(h, w[p + "up_proj.weight"])
            down = F.linear(F.silu(gate) * up, w[p + "down_proj.weight"])
            out[rows] = out[rows] + down * probs[rows, cols, None].to(x.dtype)
        return out

    @torch.inference_mode()
    def __call__(
        self,
        features,
        prompt="<|im_start|>user\n<|ASR|>请将这段中英文语音转换为纯文本。",
    ):
        """Return normalized stem taps and four activations at layers 20 through 35."""
        if features.ndim != 2 or features.shape[1] != 2048 or not len(features):
            raise ValueError("Expected AuT and adapter output [frames,2048]")
        ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
        embed = self.read("thinker.model.embed_tokens.")["weight"]
        x = torch.cat((embed[ids], features.to(embed)))
        del embed
        taps, stations = [], []
        for i in range(36):
            w = self.read(f"thinker.model.layers.{i}.")
            n = rms(x, w["input_layernorm.weight"])
            q, k, v = [
                F.linear(n, w[f"self_attn.{key}_proj.weight"]).view(1, len(x), -1, 128)
                for key in "qkv"
            ]
            q = rope(rms(q, w["self_attn.q_norm.weight"]), 0, 128, 1e6)
            k = rope(rms(k, w["self_attn.k_norm.weight"]), 0, 128, 1e6)
            a = attention(q, k, v)[0].reshape(len(x), -1)
            x = x + F.linear(a, w["self_attn.o_proj.weight"])
            post = rms(x, w["post_attention_layernorm.weight"])
            down = self.route(post, w, i)
            x = x + down
            if i in (11, 17):
                h = x[len(ids) :].float()
                taps.append(
                    blocks(
                        (h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-6)).to(
                            x.dtype
                        )
                    )
                )
            if i >= 20:
                stations.append(
                    tuple(blocks(h[len(ids) :]) for h in (n, a, post, down))
                )
            del w
        return taps, stations
