"""Teacher-forced DuoCodec and joint text/audio negative log likelihood."""

import math
from numbers import Integral
import torch
import torch.nn.functional as F


def validate_codes(codes, offset=0):
    if len(codes) == 0 or offset < 0:
        raise ValueError("Expected a nonempty VQ sequence and nonnegative offset")
    for i, c in enumerate(codes, offset):
        if (
            not isinstance(c, Integral)
            or isinstance(c, bool)
            or not 0 <= c < 5120
            or (i % 5 < 2) != (c < 1024)
        ):
            raise ValueError(f"Invalid DuoCodec code or phase at position {i}")


def joint_nll(text_nats, audio_nats, audio_count):
    if (
        not isinstance(audio_count, Integral)
        or audio_count <= 0
        or not all(math.isfinite(v) and v >= 0 for v in (text_nats, audio_nats))
    ):
        raise ValueError("Use finite, nonnegative sums in nats and a positive VQ count")
    return (text_nats + audio_nats) / audio_count


class AudioMetrics:
    """Accumulate sums over tokens. Do not mix differently normalized logits."""

    def __init__(self):
        self.items = self.n = self.hits = self.linguistic_count = (
            self.acoustic_count
        ) = 0
        self.nats = self.linguistic_nats = self.acoustic_nats = self.full_nats = 0.0
        self.width = None

    def add(self, logits, codes, offset=0):
        validate_codes(codes, offset)
        if (
            logits.ndim != 2
            or logits.size(0) != len(codes)
            or logits.size(1) not in (5120, 74752)
        ):
            raise ValueError(
                "Provide one logit row per target, with 5120 or 74752 columns"
            )
        if self.width is not None and self.width != logits.size(1):
            raise ValueError("Do not mix vocabularies")
        y = torch.as_tensor(codes, device=logits.device, dtype=torch.long)
        z = logits.float()

        def loss(x, target):
            v = float(F.cross_entropy(x, target, reduction="sum"))
            if not math.isfinite(v):
                raise ValueError("Nonfinite NLL")
            return v

        full = 0.0
        if z.size(1) == 74752:
            full = loss(z, y + 65536)
            z = z[:, 65536:70656]
        m = y < 1024
        v = loss(z, y)
        linguistic_loss = loss(z[m, :1024], y[m]) if m.any() else 0.0
        acoustic_loss = loss(z[~m, 1024:], y[~m] - 1024) if (~m).any() else 0.0
        self.width = logits.size(1)
        self.nats += v
        self.linguistic_nats += linguistic_loss
        self.acoustic_nats += acoustic_loss
        self.full_nats += full
        self.hits += int((z.argmax(-1) == y).sum())
        self.items += 1
        self.n += len(codes)
        self.linguistic_count += int(m.sum())
        self.acoustic_count += int((~m).sum())

    def summary(self, text_nats=None):
        if not self.n:
            raise ValueError("No scored tokens")
        values = {
            "items": self.items,
            "tokens": self.n,
            "codec_nats": self.nats,
            "top1": self.hits / self.n,
            "codec_nll": self.nats / self.n,
        }
        if self.linguistic_count:
            values["linguistic_nll"] = self.linguistic_nats / self.linguistic_count
        if self.acoustic_count:
            values["acoustic_nll"] = self.acoustic_nats / self.acoustic_count
        if self.width == 74752:
            values["full_nll"] = self.full_nats / self.n
        if text_nats is not None:
            values["joint_nll"] = joint_nll(text_nats, self.nats, self.n)
        values.update(
            {
                k[:-3] + "ppl": math.exp(v)
                for k, v in values.items()
                if k.endswith("_nll")
            }
        )
        return values
