"""Two-stream Audio MoT. The 12.5 Hz checkpoint produces pairs of 25 Hz acoustic codes."""

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from .layers import SpeechStack


class AudioMoT(SpeechStack):
    """ASR and synthesis with one shared language / speech state."""

    def __init__(self, directory, parent, device="cpu", bits=2):
        super().__init__(directory, parent, device, bits, bits, duplex=False)
        self.mtp = load_file(
            str(self.directory / "audio_mtp_head.safetensors"), device=str(device)
        )

    def embed(self, kind, data):
        """Return a pair of [1, T, width] tensors suitable for forward()."""
        if kind in ("aut", "cam"):
            size = 2048 if kind == "aut" else 192
            feats = torch.as_tensor(data, device=self.device)
            if feats.ndim == 1:
                feats = feats[None]
            if feats.ndim != 2 or feats.shape[1] != size:
                raise ValueError(f"Expected [frames, {size}] for {kind}")
            if kind == "aut":
                feats = self.feature("aut", feats)
            return tuple(
                self.project(kind + "_proj_" + tag, feats)[None] for tag in "LS"
            )
        ids = torch.as_tensor(data, device=self.device, dtype=torch.long)
        if kind == "pair":
            if ids.ndim != 2 or ids.shape[1] != 2:
                raise ValueError("Expected [time, 2] local acoustic IDs")
            return tuple(
                (
                    F.embedding(ids[:, 0], self.w[f"embed_acoustic_a_{tag}.weight"])
                    + F.embedding(ids[:, 1], self.w[f"embed_acoustic_b_{tag}.weight"])
                )[None]
                for tag in "LS"
            )
        if kind not in ("text", "ctrl") or ids.ndim != 1:
            raise ValueError("Expected text, ctrl, pair, aut or cam inputs")
        table_l = (
            self.base.head("embed_tokens.weight")
            if kind == "text"
            else self.w["embed_ctrl_L.weight"]
        )
        return (
            F.embedding(ids, table_l)[None],
            F.embedding(ids, self.w[f"embed_{kind}_S.weight"])[None],
        )

    def forward(self, pieces, state=None, *, text_mode=False):
        """Prefill or extend a sequence. T mode disables the complete S→L path."""
        language, speech = (torch.cat(group, 1) for group in zip(*pieces))
        nl, ns, state = self.run(
            language, speech, state, mask=int(not text_mode), text_mode=text_mode
        )
        context = torch.cat([nl, ns], dim=-1)
        ctrl = (
            self.project("text_control_head", nl)
            if text_mode
            else self.project("audio_control_head", context)
        )
        return {
            "language": nl,
            "speech": ns,
            "context": context,
            "controls": ctrl.float(),
            "acoustic": F.linear(
                context, self.w["audio_head.weight"][1024:5120]
            ).float(),
        }, state

    def second_logits(self, context, first):
        """Predict the second code at depth 0, phase 3, given the first local acoustic ID."""
        w = self.mtp
        ids = torch.as_tensor(first, dtype=torch.long, device=self.device).reshape(-1)
        if (ids < 0).any() or (ids >= 4096).any():
            raise ValueError("acoustic IDs must be in 0..4095")
        x = context.reshape(-1, context.size(-1))
        if x.size(0) != ids.numel():
            raise ValueError("Expected one first code per context")
        x = F.layer_norm(x, (x.size(-1),), w["ctx_proj.0.weight"], w["ctx_proj.0.bias"])
        h = F.linear(x, w["ctx_proj.1.weight"])
        token = F.embedding(ids + 1024, w["tok_emb.weight"])
        u = token + w["phase_emb.weight"][3] + w["step_emb.weight"][0]
        # GRUCell's reset, update and candidate gates.
        ir, iz, inn = F.linear(F.silu(u), w["gru.weight_ih"], w["gru.bias_ih"]).chunk(
            3, -1
        )
        hr, hz, hn = F.linear(h, w["gru.weight_hh"], w["gru.bias_hh"]).chunk(3, -1)
        n = (inn + (ir + hr).sigmoid() * hn).tanh()
        h = n + (iz + hz).sigmoid() * (h - n)
        h = F.layer_norm(h, (h.size(-1),), w["norm.weight"], w["norm.bias"])
        return F.linear(h, w["out_audio.weight"][1024:5120]).float()

    @torch.no_grad()
    def recognize(self, frames, max_tokens=128, prompt_ids=(), stop_ids=()):
        """Greedy ASR from [T,2048] AuT features. Return language token IDs."""
        parts = [
            self.embed("ctrl", [13, 7]),
            self.embed("aut", frames),
            self.embed("ctrl", [8, 6]),
        ]
        state = None
        if len(prompt_ids):
            _, state = self.forward([self.embed("text", prompt_ids)], text_mode=True)
        output, state = self.forward(parts, state)
        result = []
        for _ in range(max_tokens):
            scores = self.text_logits(output["language"][0, -1])
            value, index = scores.max(dim=-1)
            if output["controls"][0, -1, 0] > value or int(index) in stop_ids:
                break
            result.append(int(index))
            if len(result) < max_tokens:
                output, state = self.forward([self.embed("text", [result[-1]])], state)
        return result

    @torch.no_grad()
    def synthesize(self, text_ids, cam=None, max_ticks=80, min_ticks=3):
        """Greedy TTS. Each completed tick contributes two local acoustic IDs."""
        prefix = [
            self.embed("ctrl", [5, 9]),
            self.embed("text", text_ids),
            self.embed("ctrl", [10]),
        ]
        _, state = self.forward(prefix, text_mode=True)
        start = [self.embed("ctrl", [14, 4])]
        if cam is not None:
            start.insert(0, self.embed("cam", cam))
        output, state = self.forward(start, state)
        result = []
        for tick in range(max_ticks):
            score, a = output["acoustic"][0, -1].max(dim=-1)
            if tick >= min_ticks and output["controls"][0, -1, 1] > score:
                break
            b = self.second_logits(output["context"][0, -1], a).argmax()
            result.extend((int(a), int(b)))
            if tick + 1 < max_ticks:
                output, state = self.forward([self.embed("pair", [result[-2:]])], state)
        return result
