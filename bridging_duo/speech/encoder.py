"""duplex's strictly causal 120 ms audio encoder, with per-session streaming caches."""

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from ..backbone import attention


class StreamingEncoder:
    """Call push with normalized mono 16 kHz float samples, one state per conversation."""

    def __init__(self, directory, device="cpu"):
        root = Path(directory)
        self.device = torch.device(device)
        cfg = json.loads((root / "aut_8p33hz_config.json").read_text(encoding="utf-8"))
        if cfg["samples_per_tick"] != 1920 or cfg["encoder_layers"] != 24:
            raise ValueError("Expected the 24-layer duplex encoder")
        self.w = load_file(str(root / "aut_8p33hz.safetensors"), device=str(device))
        self.filters = torch.from_numpy(
            np.load(root / "mel_filters.npy", allow_pickle=False)
        )
        self.filters = self.filters.float().to(self.device)
        self.window = torch.hann_window(400, device=self.device)
        self.dtype = self.w["conv2d1.weight"].dtype
        inv = torch.exp(-math.log(10000.0) / 511 * torch.arange(512).float())
        phase = torch.arange(1500)[:, None] * inv[None, :]
        self.pe = torch.cat((phase.sin(), phase.cos()), dim=1).to(
            self.device, self.dtype
        )
        self.reset()

    def reset(self):
        self.samples = torch.zeros(240, device=self.device)
        self.peak = None
        self.cache = [None] * 24
        self.conv = [None, None]
        self.position = 0

    def _logmel(self, count):
        frames = self.samples[: 240 + count * 1920].unfold(0, 400, 160)
        self.samples = self.samples[count * 1920 :].clone()
        power = torch.fft.rfft(frames * self.window).abs().square()
        logs = (self.filters.T @ power.T).clamp_min(1e-10).log10()
        if self.peak is None:
            self.peak = logs[:, :12].amax()
        running = torch.maximum(logs.amax(0).cummax(0).values, self.peak)
        self.peak = running[-1].clone()
        return ((torch.maximum(logs, running - 8.0) + 4.0) / 4.0).to(self.dtype)

    def _frontend(self, x):
        for i, stride in enumerate((2, 2, 3)):
            if i < 2:
                tail = self.conv[i]
                self.conv[i] = x[..., -1:].clone()
                x = F.pad(x, (1, 0)) if tail is None else torch.cat((tail, x), -1)
            key = f"conv2d{i + 1}"
            x = F.gelu(
                F.conv2d(
                    x,
                    self.w[key + ".weight"],
                    self.w[key + ".bias"],
                    stride=(2, stride),
                    padding=(1, 0),
                )
            )
        return F.linear(x.permute(0, 3, 1, 2).flatten(2), self.w["conv_out.weight"])

    @torch.no_grad()
    def push(self, waveform):
        """Return [completed ticks, 2048]. An incomplete tick stays buffered."""
        x = torch.as_tensor(waveform, device=self.device, dtype=torch.float32)
        if x.ndim != 1:
            raise ValueError("Expected mono waveform [samples]")
        self.samples = torch.cat((self.samples, x))
        count = (self.samples.numel() - 240) // 1920
        if count == 0:
            return torch.empty((0, 2048), device=self.device, dtype=self.dtype)

        def norm(tag, value):
            return F.layer_norm(
                value, (1024,), self.w[tag + ".weight"], self.w[tag + ".bias"]
            )

        def linear(tag, value):
            return F.linear(value, self.w[tag + ".weight"], self.w[tag + ".bias"])

        pos = (torch.arange(count, device=self.device) + self.position).clamp_max(1499)
        x = self._frontend(self._logmel(count)[None, None]) + self.pe[pos]
        self.position += count
        for i in range(24):
            name = f"layers.{i}."
            h = norm(name + "self_attn_layer_norm", x)
            qkv = [
                linear(name + "self_attn." + tag + "_proj", h).view(1, count, 16, 64)
                for tag in "qkv"
            ]
            out, self.cache[i] = attention(*qkv, self.cache[i])
            x = x + linear(name + "self_attn.out_proj", out.flatten(2))
            mid = F.gelu(linear(name + "fc1", norm(name + "final_layer_norm", x)))
            x = x + linear(name + "fc2", mid)
        return linear("proj2", F.gelu(linear("proj1", norm("ln_post", x))))[0]

    def finish(self):
        """Flush a last fragment of at least 40 ms, then clear the session."""
        remaining = self.samples.numel() - 240
        padding = 1920 - remaining if remaining >= 640 else 0
        output = self.push(torch.zeros(padding, device=self.device))
        self.reset()
        return output
