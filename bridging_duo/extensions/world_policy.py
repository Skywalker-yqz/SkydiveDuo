"""World-to-policy conditioning in Section 4.4, with an external frozen action expert."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@torch.no_grad()
def pool_world(bridge: Tensor, video: Tensor, latents: Tensor) -> dict[str, Tensor]:
    """Pool frozen world outputs once, before policy denoising.

    bridge:  [B, slots, width], final bridge states.
    video:   [B, T * 16 * 16, width], final video states in frame-major order.
    latents: [B, 16, T, 32, 32], after the last world Euler step.
    """
    if latents.ndim != 5 or latents.shape[1] != 16 or latents.shape[-2:] != (32, 32):
        raise ValueError("Expected world latents with shape [B, 16, T, 32, 32]")
    b, _, t, _, _ = latents.shape
    if t < 2 or bridge.ndim != 3 or bridge.shape[0] != b:
        raise ValueError("Expected at least two frames and a matching bridge batch")
    width = bridge.shape[-1]
    if video.shape != (b, t * 16 * 16, width):
        raise ValueError("Expected a 16 by 16 grid per latent frame")

    def pool(x: Tensor, stride: int) -> Tensor:
        # [B, T, C, H, W] -> [B, T * 4 * 4, C]
        cells = F.avg_pool2d(x.flatten(0, 1), kernel_size=stride, stride=stride)
        return cells.permute(0, 2, 3, 1).reshape(b, -1, cells.shape[1])

    frames = video.reshape(b, t, 16, 16, width).permute(0, 1, 4, 2, 3)
    delta = (latents[:, :, 1:] - latents[:, :, :1]).transpose(1, 2).float()
    return {
        "w_bridge": bridge.detach(),
        "w_frames": pool(frames, 4).to(bridge.dtype),
        "w_lat_delta": pool(delta, 8).to(bridge.dtype),
    }


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + 1e-6)
        return (y * self.weight.float()).to(x.dtype)


class WorldEncoderForPolicy(nn.Module):
    """Project pooled states and add type, slot, spatial and temporal positions."""

    def __init__(self, world_dim=512, d_p=512, t_lat=9, num_bridge_slots=64):
        super().__init__()
        if t_lat < 2:
            raise ValueError("At least two latent frames are required")
        self.t_lat = t_lat
        self.bridge_norm = RMSNorm(world_dim)
        self.bridge_proj = nn.Linear(world_dim, d_p, bias=False)
        self.frame_norm = RMSNorm(world_dim)
        self.frame_proj = nn.Linear(world_dim, d_p, bias=False)
        self.delta_norm = RMSNorm(16)
        self.delta_proj = nn.Sequential(
            nn.Linear(16, d_p), nn.SiLU(), nn.Linear(d_p, d_p)
        )
        self.type_emb = nn.Embedding(3, d_p)
        self.frame_pos = nn.Embedding(t_lat, d_p)
        self.spatial_pos = nn.Embedding(16, d_p)
        self.slot_pos = nn.Embedding(num_bridge_slots, d_p)

    def forward(self, world: Mapping[str, Tensor]) -> Tensor:
        ref = self.bridge_proj.weight
        br, fr, dl = (
            world[k].detach().to(ref) for k in ("w_bridge", "w_frames", "w_lat_delta")
        )
        b = br.shape[0]
        width = self.bridge_proj.in_features
        if (
            br.shape != (b, self.slot_pos.num_embeddings, width)
            or fr.shape != (b, self.t_lat * 16, width)
            or dl.shape != (b, (self.t_lat - 1) * 16, 16)
        ):
            raise ValueError("Unexpected pooled world shapes for this encoder")
        frame_positions = self.frame_pos.weight.repeat_interleave(16, dim=0)
        spatial_positions = self.spatial_pos.weight.repeat(self.t_lat, 1)
        types = self.type_emb.weight
        br = self.bridge_proj(self.bridge_norm(br)) + types[0] + self.slot_pos.weight
        fr = (
            self.frame_proj(self.frame_norm(fr))
            + types[1]
            + frame_positions
            + spatial_positions
        )
        dl = (
            self.delta_proj(self.delta_norm(dl))
            + types[2]
            + frame_positions[16:]
            + spatial_positions[16:]
        )
        return torch.cat([br, fr, dl], dim=1)


class WorldToPolicyCrossAttn(nn.Module):
    """Keep a learned null key/value visible even if a full world is masked out."""

    def __init__(self, d_p=512, heads=8):
        super().__init__()
        if heads <= 0 or d_p % heads:
            raise ValueError(
                "The policy width must be divisible by the number of heads"
            )
        self.heads = heads
        self.head_dim = d_p // heads
        self.norm_q = RMSNorm(d_p)
        self.norm_kv = RMSNorm(d_p)
        self.q = nn.Linear(d_p, d_p, bias=False)
        self.k = nn.Linear(d_p, d_p, bias=False)
        self.v = nn.Linear(d_p, d_p, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.o = nn.Linear(d_p, d_p, bias=False)
        self.null_kv = nn.Parameter(torch.randn(1, 1, d_p) * 0.02)

    def forward(self, p_act: Tensor, world_kv: Tensor, world_mask: Tensor) -> Tensor:
        b = p_act.shape[0]
        null = self.null_kv.to(world_kv.dtype).expand(b, 1, -1)
        kv_in = self.norm_kv(torch.cat([null, world_kv], dim=1))
        full_mask = F.pad(world_mask, (1, 0), value=True)

        def split(t):
            return t.reshape(b, t.shape[1], self.heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(split(self.q(self.norm_q(p_act))))
        k = self.k_norm(split(self.k(kv_in)))
        v = split(self.v(kv_in))
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=full_mask[:, None, None, :]
        )
        return p_act + self.o(y.transpose(1, 2).flatten(2))


class PolicyBufferPBlock(nn.Module):
    """One expert read, one world read and one zero-initialized expert write."""

    def __init__(self, expert_dim=1024, d_p=512, ffn_dim=1536, heads=8):
        super().__init__()
        self.norm_e = RMSNorm(expert_dim)
        self.a_ep = nn.Linear(expert_dim, d_p, bias=False)
        self.world_cross = WorldToPolicyCrossAttn(d_p=d_p, heads=heads)
        self.heads = heads
        self.head_dim = d_p // heads
        self.norm1 = RMSNorm(d_p)
        self.qkv = nn.Linear(d_p, 3 * d_p, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_p, d_p, bias=False)
        self.norm2 = RMSNorm(d_p)
        self.w_gate = nn.Linear(d_p, ffn_dim, bias=False)
        self.w_up = nn.Linear(d_p, ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, d_p, bias=False)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d_p, 6 * d_p))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)
        with torch.no_grad():
            self.ada[1].bias[2 * d_p : 3 * d_p].fill_(0.2)
            self.ada[1].bias[5 * d_p : 6 * d_p].fill_(0.2)
        self.norm_p_out = RMSNorm(d_p)
        self.b_pe = nn.Linear(d_p, expert_dim, bias=False)
        nn.init.zeros_(self.b_pe.weight)

    def forward(self, x_e, p_act, c_act, world_kv, world_mask):
        b, n, _ = p_act.shape
        p_act = p_act + self.a_ep(self.norm_e(x_e).to(p_act.dtype))
        p_act = self.world_cross(p_act, world_kv, world_mask)
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(c_act)[:, None, :].chunk(6, dim=-1)
        h = self.norm1(p_act) * (1.0 + sc1) + sh1
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = self.q_norm(q.reshape(b, n, self.heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(k.reshape(b, n, self.heads, self.head_dim).transpose(1, 2))
        v = v.reshape(b, n, self.heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
        p_act = p_act + g1 * self.proj(attn)
        h = self.norm2(p_act) * (1.0 + sc2) + sh2
        p_act = p_act + g2 * self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))
        return x_e + self.b_pe(self.norm_p_out(p_act)).to(x_e.dtype), p_act


class WorldPolicyBridge(nn.Module):
    """All trainable Stage B layers. Supply the frozen expert via an indexed callback."""

    def __init__(
        self,
        *,
        depth=18,
        expert_dim=1024,
        d_p=512,
        ffn_dim=1536,
        heads=8,
        world_dim=512,
        t_lat=9,
        num_bridge_slots=64,
        action_horizon=10,
        action_dim=32,
    ):
        super().__init__()
        self.world_enc = WorldEncoderForPolicy(world_dim, d_p, t_lat, num_bridge_slots)
        self.p_action_in = nn.Linear(action_dim, d_p)
        self.p_step_pos = nn.Embedding(action_horizon, d_p)
        self.p_cond_mlp = nn.Sequential(
            nn.Linear(256 + 8 + 1, d_p), nn.SiLU(), nn.Linear(d_p, d_p)
        )
        self.p_blocks = nn.ModuleList(
            PolicyBufferPBlock(expert_dim, d_p, ffn_dim, heads) for _ in range(depth)
        )

    def forward(
        self,
        x_e: Tensor,
        expert_layer: Callable[[int, Tensor], Tensor],
        noisy_actions: Tensor,
        time: Tensor,
        state: Tensor,
        world: Mapping[str, Tensor],
        world_valid: Tensor | None = None,
    ) -> Tensor:
        """Return expert hidden states before the frozen final normalization and flow head."""
        b = x_e.shape[0]
        horizon = self.p_step_pos.num_embeddings
        if noisy_actions.shape != (
            b,
            horizon,
            self.p_action_in.in_features,
        ) or x_e.shape[:2] != (
            b,
            horizon,
        ):
            raise ValueError("Expected matching action and expert sequences")
        if time.shape != (b,) or state.shape != (b, 8):
            raise ValueError("Expected time [B] and state [B, 8]")
        if world_valid is None:
            world_valid = torch.ones(b, dtype=torch.bool, device=x_e.device)
        if world_valid.shape != (b,) or world_valid.dtype != torch.bool:
            raise ValueError("Expected a boolean world_valid mask [B]")
        world_kv = self.world_enc(world)
        if world_kv.shape[0] != b:
            raise ValueError("Expected one world per action sequence")
        world_mask = world_valid[:, None].expand(b, world_kv.shape[1])
        freq = torch.arange(128, device=x_e.device, dtype=torch.float32)
        phase = (
            time.float()[:, None] * 1000.0 * torch.exp(-math.log(10000.0) * freq / 128)
        )
        cond = torch.cat(
            [phase.sin(), phase.cos(), state.float(), world_valid.float()[:, None]],
            dim=-1,
        )
        dtype = self.p_action_in.weight.dtype
        c_act = self.p_cond_mlp(cond.to(dtype))
        p_act = (
            self.p_action_in(noisy_actions.to(dtype))
            + self.p_step_pos.weight
            + c_act[:, None, :]
        )
        for i, block in enumerate(self.p_blocks):
            x_e = expert_layer(i, x_e)
            x_e, p_act = block(x_e, p_act, c_act, world_kv, world_mask)
        return x_e


@torch.no_grad()
def sample_actions(
    flow: Callable[[Tensor, Tensor, Tensor], Tensor],
    noise: Tensor,
    *,
    steps: int = 10,
    guidance: float = 1.0,
) -> Tensor:
    """Integrate from t=1 to t=0. flow(x, t, world_valid) returns the action velocity."""
    if steps <= 0:
        raise ValueError("steps must be positive")
    valid = torch.ones(noise.shape[0], dtype=torch.bool, device=noise.device)
    x = noise.float()
    for i in range(steps):
        time = x.new_full((x.shape[0],), 1.0 - i / steps)
        velocity = flow(x, time, valid)
        if guidance != 1.0:
            dropped = flow(x, time, ~valid)
            velocity = dropped + guidance * (velocity - dropped)
        x = x - velocity.float() / steps
    return x
