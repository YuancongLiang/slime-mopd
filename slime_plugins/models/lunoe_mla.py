"""LUNOE packed-training MLA, shared by the learner and cached decoding."""

import torch
from torch import nn
from torch.nn import functional as F


def packed_positions(cu_seqlens, length):
    indices = torch.arange(length, device=cu_seqlens.device, dtype=cu_seqlens.dtype)
    return indices - cu_seqlens[torch.bucketize(indices, cu_seqlens[1:], right=True)]


class RMSNorm1p(nn.Module):
    def __init__(self, size, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(size))

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps) * (1 + self.weight.float())).to(x.dtype)


class MLAProjection(nn.Module):
    """Expand two NRAD key groups and eight value heads for standard attention."""

    def __init__(self, config):
        super().__init__()
        h, d, r = config.hidden_size, config.head_dim, config.mla_rank
        n, g, p = config.num_attention_heads, config.mla_k_groups, config.mla_rope_dim
        if config.mla_norm_mode != "NRAD" or config.mla_v_decoder_heads != n or n % g or p % 2 or not 0 < p < d:
            raise ValueError("Expected LUNOE NRAD with grouped keys, per-head values and partial NeoX RoPE")
        self.heads, self.groups, self.dim, self.rotary = n, g, d, p
        self.theta = config.rope_parameters["rope_theta"]
        self.eps = config.mla_nrad_eps
        self.guard = config.mla_nrad_ratio_guard
        self.q_proj = nn.Linear(h, n * 2 * d, bias=False)
        self.q_norm = RMSNorm1p(d, config.rms_norm_eps)
        self.k_norm = RMSNorm1p(d, config.rms_norm_eps)
        self.down = nn.Parameter(torch.empty(r, h))
        self.uk = nn.Parameter(torch.empty(g, d - p, r))
        self.uv = nn.Parameter(torch.empty(n, d, r))
        self.wkr = nn.Parameter(torch.empty(g, p, h))
        self.reference_wkc = nn.Parameter(torch.empty(g, d - p, h))

    def forward(self, x, positions):
        t, n, g, d, p = x.size(0), self.heads, self.groups, self.dim, self.rotary
        q, gate = self.q_proj(x).view(t, n, 2 * d).chunk(2, dim=-1)
        q = self.q_norm(q)
        c = F.linear(x, self.down)
        v = F.linear(c, self.uv.flatten(0, 1)).view(t, n, d)

        # Compute NRAD lengths in fp32 even under autocast. Guard the ratio before scaling.
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            content = F.linear(c.float(), self.uk.float().flatten(0, 1)).view(t, g, d - p)
            raw = F.linear(xf, self.wkr.float().flatten(0, 1)).view(t, g, p)
            ref = F.linear(xf, self.reference_wkc.float().flatten(0, 1)).view(t, g, d - p)
            inv = ((ref.square().sum(-1) + raw.square().sum(-1)) / d + self.eps).rsqrt()
            actual = torch.linalg.vector_norm(content, dim=-1)
            ratio = torch.linalg.vector_norm(ref, dim=-1) / actual.clamp_min(self.eps)
            bad = (actual < self.eps) | (ratio > self.guard) | ~torch.isfinite(ratio)
            eta = torch.where(bad, 1.0, ratio) * inv

            freq = self.theta ** (-torch.arange(0, p, 2, device=x.device, dtype=torch.float32) / p)
            phase = positions.float()[:, None, None] * freq
            cos, sin = phase.cos(), phase.sin()

            def rotate(z):
                a, b = z.chunk(2, dim=-1)
                return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)

            # Packed training scales BOTH content operands. Only K gets gamma on RoPE.
            gamma = 1 + self.k_norm.weight.float()
            qr = rotate(q[..., :p].float())
            kr = rotate(raw * inv[..., None] * gamma[:p])
            q = torch.cat((qr, q[..., p:].float() * gamma[p:]), dim=-1)
            k = torch.cat((kr, content * eta[..., None] * gamma[p:]), dim=-1)
        return q.to(x.dtype), k.to(x.dtype).repeat_interleave(n // g, dim=1), v, gate


def gated_output(attention, gate):
    return attention.reshape_as(gate).mul(gate.sigmoid()).flatten(1)
