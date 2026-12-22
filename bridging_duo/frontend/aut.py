"""Local 12.5 Hz waveform frontend for Audio MoT and the EditX listening branch."""

import math
from pathlib import Path
import wave

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..shards import INDEX, load_index, read_indexed, read_shard


def read_wav16k(path):
    """Read mono, signed 16-bit PCM WAV into a normalized float32 vector."""
    with wave.open(str(path), "rb") as stream:
        if (stream.getnchannels(), stream.getframerate(), stream.getsampwidth()) != (
            1,
            16000,
            2,
        ):
            raise ValueError("Expected mono 16 kHz PCM16 WAV")
        samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
        if samples.size != stream.getnframes():
            raise ValueError("Incomplete WAV file")
    return torch.from_numpy(samples.astype(np.float32) / 32768)


def _mel_filters():
    """Area-normalized Slaney triangles for a 400-point FFT at 16 kHz."""
    log_step = np.log(6.4) / 27
    mel = np.linspace(0, 15 + np.log(8) / log_step, 130)
    hz = np.where(mel < 15, mel * (1000 / 15), 1000 * np.exp(log_step * (mel - 15)))
    bins = np.linspace(0, 8000, 201)[:, None]
    up = (bins - hz[:-2]) / (hz[1:-1] - hz[:-2])
    down = (hz[2:] - bins) / (hz[2:] - hz[1:-1])
    triangles = np.maximum(0, np.minimum(up, down))
    return torch.from_numpy((triangles * (2 / (hz[2:] - hz[:-2]))).astype(np.float32))


def _align(hidden, target):
    """Select centers in each 104-to-100 window, rescaling the final partial window."""
    parts = []
    for window in hidden.split(104):
        count = min(target, 100)
        if count == 0:
            break
        if count > window.shape[0]:
            raise ValueError("Insufficient native frames")
        grid = torch.arange(count, device=window.device)
        indices = ((2 * grid + 1) * window.shape[0]) // (2 * count)
        parts.append(window.index_select(0, indices))
        target -= count
    if target:
        raise ValueError("Missing alignment window")
    return torch.cat(parts) if parts else hidden[:0]


class _Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(1024, 1024)
        self.k_proj = nn.Linear(1024, 1024)
        self.v_proj = nn.Linear(1024, 1024)
        self.out_proj = nn.Linear(1024, 1024)

    def forward(self, x, blocked):
        q, k, v = (
            proj(x).reshape(-1, 16, 64).transpose(0, 1)
            for proj in (self.q_proj, self.k_proj, self.v_proj)
        )
        scores = (q @ k.transpose(1, 2)) * (64**-0.5)
        scores.masked_fill_(blocked, -torch.inf)
        weights = scores.softmax(-1, dtype=torch.float32).to(x.dtype)
        return self.out_proj((weights @ v).transpose(0, 1).reshape(-1, 1024))


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn_layer_norm = nn.LayerNorm(1024)
        self.self_attn = _Attention()
        self.final_layer_norm = nn.LayerNorm(1024)
        self.fc1 = nn.Linear(1024, 4096)
        self.fc2 = nn.Linear(4096, 1024)

    def forward(self, x, blocked):
        x = x + self.self_attn(self.self_attn_layer_norm(x), blocked)
        return x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))


class _Tower(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv2d1 = nn.Conv2d(1, 480, 3, stride=2, padding=1)
        self.conv2d2 = nn.Conv2d(480, 480, 3, stride=2, padding=1)
        self.conv2d3 = nn.Conv2d(480, 480, 3, stride=2, padding=1)
        self.conv_out = nn.Linear(480 * 16, 1024, bias=False)
        self.layers = nn.ModuleList(_Layer() for _ in range(24))
        self.ln_post = nn.LayerNorm(1024)
        self.proj1 = nn.Linear(1024, 1024)
        self.proj2 = nn.Linear(1024, 2048)

    def forward(self, mel, positions):
        # Every 100 mel frames get independent convolution padding and positions.
        pieces = mel.T.split(100)
        lengths = [(len(piece) + 7) // 8 for piece in pieces]
        batches = nn.utils.rnn.pad_sequence(pieces, batch_first=True).transpose(1, 2)
        rows = []
        for part in batches.split(32):
            x = F.gelu(self.conv2d1(part[:, None]))
            x = F.gelu(self.conv2d2(x))
            x = F.gelu(self.conv2d3(x))
            x = self.conv_out(x.permute(0, 3, 1, 2).flatten(2))
            rows.append(x + positions[: x.shape[1]])
        x = torch.cat([chunk[:n] for chunk, n in zip(torch.cat(rows), lengths)])
        # Each query sees all preceding pairs and both members of its own pair.
        pairs = torch.arange(x.shape[0], device=x.device) // 2
        blocked = pairs[:, None] < pairs[None, :]
        for layer in self.layers:
            x = layer(x, blocked)
        x = _align(x, mel.shape[-1] // 8)
        return self.proj2(F.gelu(self.proj1(self.ln_post(x))))


class _Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(2048)
        self.proj = nn.Sequential(
            nn.Linear(2048, 2048), nn.GELU(), nn.Linear(2048, 2048)
        )

    def forward(self, x):
        return x + self.proj(self.norm(x))


def _load_audio(root, prefixes):
    index = root / INDEX
    if index.exists() or index.is_symlink():
        items = read_indexed(root, load_index(root), prefixes)
    else:
        items = read_shard(root, "model.safetensors", prefixes=prefixes)
    return {k.removeprefix("thinker."): v for k, v in items.items()}


class AuT15B(nn.Module):
    """Frozen encoder. Use from_pretrained with your own local donor checkpoint."""

    def __init__(self, mode):
        super().__init__()
        if mode not in ("audio-mot", "duo-editx"):
            raise ValueError("Set mode to 'audio-mot' or 'duo-editx'")
        self.mode = mode
        with torch.device("meta"):
            self.audio_tower = _Tower()
            self.audio_adapter = _Adapter() if mode == "duo-editx" else None

    @classmethod
    def from_pretrained(cls, directory, *, mode, device="cpu", dtype=torch.float32):
        """Read only audio tensors. Never import checkpoint code or fetch remote files."""
        if dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("Expected torch.float32 or torch.bfloat16")
        model = cls(mode)
        prefixes = ("thinker.audio_tower.",)
        if model.audio_adapter is not None:
            prefixes += ("thinker.audio_adapter.",)
        weights = _load_audio(Path(directory), prefixes)
        model.load_state_dict(weights, strict=True, assign=True)
        model.to(device=device, dtype=dtype)
        inv = torch.exp(-math.log(10000) / 511 * torch.arange(512).float())
        phase = torch.arange(13)[:, None] * inv
        pos = torch.cat([phase.sin(), phase.cos()], dim=1)
        model.register_buffer(
            "positions", pos.to(device=device, dtype=dtype), persistent=False
        )
        model.register_buffer("filters", _mel_filters().to(device), persistent=False)
        model.register_buffer(
            "window", torch.hann_window(400, device=device), persistent=False
        )
        return model.eval().requires_grad_(False)

    def _log_mel(self, samples):
        # Drop the last centered STFT frame, giving floor(samples / 160) rows.
        padded = F.pad(samples[None], (200, 200), mode="reflect")[0]
        frames = padded.unfold(0, 400, 160)[:-1]
        power = torch.fft.rfft(frames * self.window).abs().square()
        log = (self.filters.T @ power.T).clamp_min(1e-10).log10()
        peak = log.amax(0)
        running = peak.cummax(0).values
        running[:32] = peak[:32].amax()
        return (torch.maximum(log, running - 8) + 4) / 4

    @torch.no_grad()
    def forward(self, waveform):
        """Encode one mono, floating-point 16 kHz utterance as [frames, 2048]."""
        samples = torch.as_tensor(waveform, device=self.window.device)
        if samples.ndim != 1 or not samples.is_floating_point():
            raise ValueError(
                "Expected a mono floating-point waveform of shape [samples]"
            )
        samples = samples.float()
        if not torch.isfinite(samples).all():
            raise ValueError("Waveform contains NaN or infinity")
        mel_count = len(samples) // 160
        count = mel_count // 8
        if self.audio_adapter is not None and mel_count:
            # Keep a stable 26/25 alignment ratio on growing EditX prefixes.
            count = max(1, count)
            length = ((mel_count + 199) // 200) * 32000
            samples = F.pad(samples[:length], (0, max(0, length - len(samples))))
        if not count:
            return self.positions.new_empty((0, 2048))
        mel = self._log_mel(samples).to(self.positions.dtype)
        features = self.audio_tower(mel, self.positions)
        if self.audio_adapter is not None:
            features = self.audio_adapter(features)
        return features[:count].contiguous()
