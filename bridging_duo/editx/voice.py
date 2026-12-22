"""Step-Audio-EditX rendering through the 16 direct L2 → V bridges."""

from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from ..backbone import LanguageWeights, projection, rms
from .language import bridge_weights, embedding, mixer, mlp

AUDIO = 65536
SIZE = 5120
PORTS = ("qkv", "o", "ffn_gu", "ffn_dn")
DEFAULT_SYSTEM = "你是一个自然、富有表现力的全双工语音助手。请严格按用户的音色、情绪、语速和方言要求口语化表达。"


def schedule(prefix, answer, steps):
    """Advance by two text tokens per block of ten VQ predictions, then use -2."""
    if steps <= 0 or not answer:
        raise ValueError(
            "Provide a positive number of steps and an answer including its end marker"
        )
    ids = list(prefix)
    anchors = []
    for start in range(0, steps, 10):
        offset = 2 * (start // 10)
        ids.extend(answer[offset : offset + 2] or [-2])
        anchors.append(len(ids) - 1)
    return ids, anchors


def voice_prefix(sp, text="", reference=None):
    """Use a previous speaker reference only when at least five frames are available."""
    enc = sp.encode
    ids = [1, 4]
    if reference is not None and len(reference) >= 25:
        ids += enc(
            "system\nGenerate audio with the following timbre, prosody and speaking style\n\n"
            "[speaker_start]\nspeaker name: default\nspeaker prompt text: \n\nspeaker audio tokens: \n"
        )
        ids += [AUDIO + c for c in reference[:200]]
        ids += enc("\n[speaker_end]\n")
    else:
        ids += enc("system\nGenerate natural speech audio.\n")
    ids += [3, 4] + enc("human\n") + [35]
    if text.strip():
        ids += enc(text.strip())[:240]
    return ids + [3, 4] + enc("assistant\n")


def project_ports(w, index, features, cam, steps):
    """One low-rank projection per port followed by phase modulation and readout."""
    phase = torch.arange(steps, device=cam.device)
    for name, feature in zip(PORTS, features, strict=True):
        p = f"link_L2_V.{index}.l2_to_v_{name}."
        z = F.linear(feature, w[p + "a.weight"])
        z = z[phase // 10] * (1 + w[p + "phase_gamma"][phase % 10])
        delta = F.linear(z, w[p + "b.weight"]) * z.shape[-1] ** -0.5
        if name != "ffn_dn":
            p = f"link_CAM_V.{index}.c_{name}."
            s = F.linear(cam, w[p + "a.weight"])
            delta = delta + F.linear(s, w[p + "b.weight"]) * s.shape[-1] ** -0.5
        yield delta


def language_features(parent, w, ids, anchors):
    """Return only the four activations used at the 16 coupled layers."""
    x = embedding(parent, w, [ids])
    feats = []
    for i in range(64):
        layer = parent.layer(i)
        n = rms(x, layer["input_layernorm.weight"], 1)
        out, a, _ = mixer(layer, n)
        x = x + out
        post = rms(x, layer["post_attention_layernorm.weight"], 1)
        mid = F.silu(projection(layer, "mlp.gate_proj", post)) * projection(
            layer, "mlp.up_proj", post
        )
        x = x + projection(layer, "mlp.down_proj", mid)
        if i % 4 == 3:
            feats.append(tuple(t[0, anchors] for t in (n, a, post, mid)))
    h = rms(x[0, anchors], parent.head("norm.weight"), 1)
    cam = F.normalize(mlp(w, "cam_out", h[:1], "_T"), dim=-1, eps=1e-6).to(x.dtype)
    return feats, cam, mlp(w, "eos_t", h), mlp(w, "gate_t", h)


def alibi(positions, device):
    """Square-root ALiBi bias for 48 attention heads."""
    slopes = torch.cat(
        (
            torch.pow(2.0 ** (-8 / 32), torch.arange(1, 33, dtype=torch.float32)),
            torch.pow(2.0 ** (-4 / 32), torch.arange(1, 33, 2, dtype=torch.float32)),
        )
    ).to(device)
    i = torch.arange(positions, device=device)
    d = i[:, None] - i[None, :]
    return (-slopes[:, None, None] * d.clamp_min(0).float().sqrt()).masked_fill(
        d < 0, -torch.inf
    )


def step_norm(x, w):
    return (
        x
        * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-5).to(x.dtype)
        * w
    )


def render_layer(x, w, li, bias, delta, cache=None):
    """Only the last prompt token and subsequent audio slots receive deltas."""
    p = f"model.layers.{li}."

    def weight(key):
        return w[p + key + ".weight"]

    def add(y, index):
        if delta is None:
            return y
        offset = y.size(0) - delta[index].size(0)
        return torch.cat((y[:offset], y[offset:] + delta[index]), dim=0)

    n = step_norm(x, weight("input_layernorm"))
    qkv = torch.cat([F.linear(n, weight(f"self_attn.{c}_proj")) for c in "qkv"], -1)
    q, k, v = [
        y.view(len(x), -1, 64).transpose(0, 1)
        for y in add(qkv, 0).split((3072, 256, 256), -1)
    ]
    if cache is not None:
        k, v = torch.cat((cache[0], k), 1), torch.cat((cache[1], v), 1)
    # The prompt and generation use the same causal softmax.
    scores = (q @ k.repeat_interleave(12, 0).transpose(1, 2)).float() / 8 + bias
    out = (
        (scores.softmax(-1).to(x.dtype) @ v.repeat_interleave(12, 0))
        .transpose(0, 1)
        .reshape(len(x), 3072)
    )
    x = x + add(F.linear(out, weight("self_attn.o_proj")), 1)
    n = step_norm(x, weight("post_attention_layernorm"))
    gu = torch.cat([F.linear(n, weight(f"mlp.{c}_proj")) for c in ("gate", "up")], -1)
    gate, up = add(gu, 2).chunk(2, -1)
    return x + add(F.linear(F.silu(gate) * up, weight("mlp.down_proj")), 3), (k, v)


class Voice:
    """Teacher forcing and greedy generation for one utterance at a time."""

    def __init__(self, checkpoint, language, editx, device="cpu"):
        from tokenizers import Tokenizer
        from sentencepiece import SentencePieceProcessor

        self.parent = LanguageWeights(language, device)
        self.tok = Tokenizer.from_file(str(Path(language) / "tokenizer.json"))
        self.sp = SentencePieceProcessor(
            model_file=str(Path(editx) / "tokenizer.model")
        )
        if (
            self.tok.token_to_id("<|im_end|>") != 248046
            or self.sp.piece_to_id("<audio_0>") != AUDIO
        ):
            raise ValueError("Unexpected language or audio tokenizer")
        self.w = bridge_weights(checkpoint, device, voice=True)
        self.v = load_file(
            str(Path(editx) / "model-00001.safetensors"), device=str(device)
        )
        if tuple(self.v["lm_head.weight"].shape) != (74752, 3072):
            raise ValueError("Expected the 3B EditX decoder")
        self.device = device

    def prepare(
        self,
        steps,
        text="",
        reference=None,
        include_text=True,
        instruction=None,
        system=DEFAULT_SYSTEM,
    ):
        if reference is not None:
            from ..evaluation.metrics import validate_codes

            validate_codes(reference)
            if len(reference) < 25:
                raise ValueError(
                    "Use at least 25 reference codes or omit the reference"
                )
        if instruction is None:
            instruction = (
                "请用自然的中文语调朗读以下内容。" if text else "请自然延续这段语音："
            )
        prefix = (
            f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n"
            f"{instruction.strip()}<|im_end|>\n<|im_start|>assistant\n"
        )

        def encode(s):
            return self.tok.encode(s, add_special_tokens=False).ids

        ids, anchors = schedule(encode(prefix), encode(text) + [248046], steps)
        vp = voice_prefix(self.sp, text if include_text else "", reference)
        if len(vp) + steps > 1280 or steps > 960 or len(ids) > 512:
            raise ValueError(
                "Exceeded the reference context limit. Split the utterance into shorter segments."
            )
        features, cam, eos, gate = language_features(self.parent, self.w, ids, anchors)
        return vp, features, cam, eos, gate

    def _run(self, ids, bias, features, cam, steps, caches=None, ports=None):
        x = F.embedding(
            torch.tensor(ids, device=self.device), self.v["model.embed_tokens.weight"]
        )
        for i in range(32):
            delta = None
            if i % 2:
                j = i // 2
                if ports is None:
                    delta = tuple(project_ports(self.w, j, features[j], cam, steps))
                else:
                    delta = ports[j]
            x, kv = render_layer(
                x, self.v, i, bias, delta, None if caches is None else caches[i]
            )
            if caches is not None:
                caches[i] = kv
        return step_norm(x[-steps:], self.v["model.norm.weight"])

    def _teacher_force(self, codes, full, prompt):
        from ..evaluation.metrics import validate_codes

        validate_codes(codes)
        vp, features, cam, eos_t, gate_t = self.prepare(len(codes), **prompt)
        ids = vp + [AUDIO + c for c in codes[:-1]]
        h = self._run(ids, alibi(len(ids), self.device), features, cam, len(codes))
        head = self.v["lm_head.weight"]
        logits = F.linear(h, head if full else head[AUDIO : AUDIO + SIZE]).float()
        return logits, h, eos_t, gate_t

    @torch.inference_mode()
    def score(self, codes, *, full=False, **prompt):
        """Return one aligned logit row per code. No target code sees itself."""
        return self._teacher_force(codes, full, prompt)[0]

    @torch.inference_mode()
    def score_with_heads(self, codes, *, full=False, **prompt):
        """Score N codes and expose raw stopping and gate logits in one pass.

        V predicts at each code position. L2 predicts at the final language
        slot of each ten-code block, including a partial final block.
        """
        logits, h, eos_t, gate_t = self._teacher_force(codes, full, prompt)
        return {
            "logits": logits,
            "eos_v_logits": mlp(self.w, "eos_v", h).squeeze(-1),
            "eos_t_logits": eos_t.squeeze(-1),
            "gate_t_logits": gate_t,
        }

    @torch.inference_mode()
    def generate(self, steps=50, prefix_codes=(), **prompt):
        """Greedy, fixed-budget diagnostic. Enforce the 2+3 codebook grammar."""
        from ..evaluation.metrics import validate_codes

        if prefix_codes:
            validate_codes(prefix_codes)
        if steps <= len(prefix_codes):
            raise ValueError("Steps must exceed the length of the audio prefix")
        vp, feats, cam, _, _ = self.prepare(steps, **prompt)
        tables = [
            tuple(project_ports(self.w, j, f, cam, steps)) for j, f in enumerate(feats)
        ]
        caches = [None] * 32
        bias = alibi(len(vp) + steps - 1, self.device)
        codes = list(prefix_codes)
        n = len(codes)
        ids = vp + [AUDIO + c for c in codes]
        while len(codes) < steps:
            end = len(vp) + n
            start = end - len(ids)
            ports = [
                tuple(y[0 if start == 0 else n : n + 1] for y in row) for row in tables
            ]
            h = self._run(ids, bias[:, start:end, :end], feats, cam, 1, caches, ports)
            lo, hi = (0, 1024) if n % 5 < 2 else (1024, SIZE)
            logits = F.linear(h, self.v["lm_head.weight"][AUDIO + lo : AUDIO + hi])
            codes.append(lo + int(logits.argmax()))
            n += 1
            ids = [AUDIO + codes[-1]]
        return codes
