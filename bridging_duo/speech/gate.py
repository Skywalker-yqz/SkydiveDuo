"""Fine-tune only the duplex outspoken readout on aligned hidden states."""

import torch
import torch.nn.functional as F
from torch import nn


class SpeechGate(nn.Module):
    """An independent FP32 copy of the pretrained readout. The base stays frozen."""

    def __init__(self, interfaces):
        super().__init__()
        self.weight = nn.Parameter(
            interfaces["outspoken_head.weight"].detach().float().clone()
        )
        self.bias = nn.Parameter(
            interfaces["outspoken_head.bias"].detach().float().clone()
        )

    def forward(self, l2, s2):
        x = torch.cat((l2, s2), dim=-1)
        return F.linear(x.float(), self.weight, self.bias).squeeze(-1)

    def update(self, output, labels, optimizer):
        """Use one binary playback label per tick, aligned to the first of five slots."""
        l2, s2 = output["l2"], output["s2"]
        if not len(l2) or len(l2) % 5 or len(l2) != len(s2):
            raise ValueError("Expected complete five-slot ticks")
        targets = torch.as_tensor(labels, dtype=torch.float32, device=l2.device)
        if (
            targets.shape != (len(l2) // 5,)
            or not ((targets == 0) | (targets == 1)).all()
        ):
            raise ValueError("Provide one binary playback label per tick")
        optimizer.zero_grad(set_to_none=True)
        logits = self(l2[::5].detach(), s2[::5].detach())
        loss = F.binary_cross_entropy_with_logits(logits, targets)
        loss.backward()
        optimizer.step()
        return loss.item()

    @torch.no_grad()
    def apply_to(self, model):
        """Replace the two entries in memory without writing through a checkpoint mapping."""
        for name in ("weight", "bias"):
            key = "outspoken_head." + name
            model.w[key] = getattr(self, name).detach().to(model.w[key]).clone()
