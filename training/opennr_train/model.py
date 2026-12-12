"""A configurable neural-rendering U-net with the block types of docs/network.md.

Training-side reference in float32/bfloat16. It follows the runtime's conventions where they decide the
function (cosine attention with a learned per-head temperature, the learned 64x64 window prior, four window
phases with a per-level counter that the decoder continues, zero tokens outside the field that still enter
the softmax, width-dependent FFNs, layer-scale skips, the head and its blend formula). It does not reproduce
the runtime's FP8 rounding; quant.py adds that for quantization-aware fine-tuning.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig

# Window-grid origins per phase, (y, x). docs/network.md "Window phases".
PHASE_ORIGINS = [(0, 0), (-4, -4), (-4, 0), (0, -4)]


def _cosine(t: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # A zero token (outside the field) stays zero rather than becoming NaN.
    return t / t.norm(dim=-1, keepdim=True).clamp_min(eps)


class LayerScale(nn.Module):
    def __init__(self, channels: int, init: float = 1.0):
        super().__init__()
        self.scale = nn.Parameter(torch.full((channels,), init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


class DenseFFN(nn.Module):
    """C -> hidden -> C, SiLU after the first layer (32-wide blocks and the ViT)."""

    def __init__(self, channels: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(channels, hidden)
        self.w2 = nn.Linear(hidden, channels)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)))


class PathFFN(nn.Module):
    """C/32 parallel paths, each C -> hidden -> 32, concatenated to C, then a C -> C layer (64-256 wide blocks)."""

    def __init__(self, channels: int, path_hidden: int, path_out: int = 32):
        super().__init__()
        self.paths = channels // path_out
        self.path_hidden = path_hidden
        self.w1 = nn.Linear(channels, self.paths * path_hidden)
        # Block-diagonal hidden -> 32 per path, as a grouped 1x1 conv.
        self.w2 = nn.Conv1d(self.paths * path_hidden, channels, 1, groups=self.paths)
        self.w3 = nn.Linear(channels, channels)

    def forward(self, x):
        shape = x.shape
        h = F.silu(self.w1(x)).reshape(-1, self.paths * self.path_hidden, 1)
        h = self.w2(h).reshape(*shape[:-1], -1)
        return self.w3(h)


class BranchFFN(nn.Module):
    """C -> C, split into C/branch branches of branch -> hidden -> branch (SiLU in the middle only), then C -> C."""

    def __init__(self, channels: int, branch: int, hidden: int):
        super().__init__()
        self.branches = channels // branch
        self.w0 = nn.Linear(channels, channels)
        self.w1 = nn.Conv1d(channels, self.branches * hidden, 1, groups=self.branches)
        self.w2 = nn.Conv1d(self.branches * hidden, channels, 1, groups=self.branches)
        self.w3 = nn.Linear(channels, channels)

    def forward(self, x):
        shape = x.shape
        h = self.w0(x).reshape(-1, shape[-1], 1)
        h = self.w2(F.silu(self.w1(h))).reshape(shape)
        return self.w3(h)


def make_ffn(cfg: ModelConfig, channels: int) -> nn.Module:
    if channels < 2 * cfg.head_dim:
        return DenseFFN(channels, max(cfg.ffn_path_hidden, 4 * channels))
    if channels >= cfg.wide_threshold:
        return BranchFFN(channels, cfg.wide_branch, cfg.wide_branch_hidden)
    return PathFFN(channels, cfg.ffn_path_hidden, cfg.head_dim)


class WindowAttention(nn.Module):
    """Scaled cosine attention inside 8x8 windows with a learned [heads, 64, 64] prior."""

    def __init__(self, channels: int, head_dim: int, window: int):
        super().__init__()
        self.heads = channels // head_dim
        self.head_dim = head_dim
        self.window = window
        tokens = window * window
        self.qkv = nn.Linear(channels, 3 * channels, bias=False)
        self.proj = nn.Linear(channels, channels)
        self.prior = nn.Parameter(torch.zeros(self.heads, tokens, tokens))
        # Learned temperature per head, kept in log space for stable training.
        self.log_scale = nn.Parameter(torch.full((self.heads,), math.log(10.0)))

    def forward(self, x: torch.Tensor, phase: int) -> torch.Tensor:
        # x: [B, H, W, C]
        B, H, W, C = x.shape
        w = self.window
        oy, ox = PHASE_ORIGINS[phase % 4]
        top, left = -oy, -ox
        gh, gw = math.ceil((H + top) / w), math.ceil((W + left) / w)
        bottom, right = gh * w - H - top, gw * w - W - left
        # Zero tokens outside the field: zero key and value, but their logit (= prior) still counts.
        xp = F.pad(x, (0, 0, left, right, top, bottom))
        windows = xp.reshape(B, gh, w, gw, w, C).permute(0, 1, 3, 2, 4, 5).reshape(B * gh * gw, w * w, C)

        qkv = self.qkv(windows).reshape(-1, w * w, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = _cosine(q) * self.log_scale.exp().view(1, -1, 1, 1)
        k = _cosine(k)
        logits = q @ k.transpose(-1, -2) + self.prior.unsqueeze(0)
        out = logits.softmax(dim=-1) @ v  # [N, heads, tokens, head_dim]
        out = out.transpose(1, 2).reshape(-1, w * w, C)
        out = self.proj(out)

        out = out.reshape(B, gh, gw, w, w, C).permute(0, 1, 3, 2, 4, 5).reshape(B, gh * w, gw * w, C)
        return out[:, top:top + H, left:left + W, :]


class GlobalAttention(nn.Module):
    """Scaled cosine attention over every token of the bottom level (the ViT)."""

    def __init__(self, channels: int, head_dim: int):
        super().__init__()
        self.heads = channels // head_dim
        self.head_dim = head_dim
        self.qkv = nn.Linear(channels, 3 * channels, bias=False)
        self.proj = nn.Linear(channels, channels)
        self.log_scale = nn.Parameter(torch.full((self.heads,), math.log(10.0)))

    def forward(self, x: torch.Tensor, phase: int = 0) -> torch.Tensor:
        B, H, W, C = x.shape
        t = x.reshape(B, H * W, C)
        qkv = self.qkv(t).reshape(B, H * W, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = _cosine(q) * self.log_scale.exp().view(1, -1, 1, 1)
        k = _cosine(k)
        out = F.scaled_dot_product_attention(q, k, v, scale=1.0)
        out = out.transpose(1, 2).reshape(B, H * W, C)
        return self.proj(out).reshape(B, H, W, C)


class Block(nn.Module):
    """y = FFN(x) + x * ffnScale;  out = Proj(Attn(QKV(y))) + y * attnScale."""

    def __init__(self, cfg: ModelConfig, channels: int, vit: bool = False):
        super().__init__()
        if vit:
            self.ffn = DenseFFN(channels, cfg.vit_mlp_ratio * channels)
            self.attn = GlobalAttention(channels, cfg.head_dim)
        else:
            self.ffn = make_ffn(cfg, channels)
            self.attn = WindowAttention(channels, cfg.head_dim, cfg.window)
        self.ffn_skip = LayerScale(channels)
        self.attn_skip = LayerScale(channels)

    def forward(self, x: torch.Tensor, phase: int) -> torch.Tensor:
        y = self.ffn(x) + self.ffn_skip(x)
        return self.attn(y, phase) + self.attn_skip(y)


def _pool(x: torch.Tensor) -> torch.Tensor:
    # [B, H, W, C] 2x2 box pool
    return F.avg_pool2d(x.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)


def _upsample(x: torch.Tensor) -> torch.Tensor:
    return x.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)


class PhaseCounter:
    """One window-phase counter per level; a decoder stage continues the count its encoder stage left."""

    def __init__(self):
        self.counts: dict[str, int] = {}

    def take(self, level: str) -> int:
        n = self.counts.get(level, 0)
        self.counts[level] = n + 1
        return n % 4


class NeuralRenderer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        c0 = cfg.widths[0]

        self.input_adapter = nn.Linear(cfg.in_channels, c0)
        self.field_in = Block(cfg, c0)
        self.down_field = nn.Linear(c0, cfg.widths[0])

        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        for i, (c, d) in enumerate(zip(cfg.widths, cfg.encoder_depths)):
            self.encoders.append(nn.ModuleList([Block(cfg, c) for _ in range(d)]))
            nxt = cfg.widths[i + 1] if i + 1 < cfg.levels else cfg.vit_dim
            self.downs.append(nn.Linear(c, nxt))

        self.vit = nn.ModuleList([Block(cfg, cfg.vit_dim, vit=True) for _ in range(cfg.vit_depth)])

        self.ups = nn.ModuleList()
        self.up_skips = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for i in reversed(range(cfg.levels)):
            c = cfg.widths[i]
            low = cfg.widths[i + 1] if i + 1 < cfg.levels else cfg.vit_dim
            self.ups.append(nn.Linear(low, c))
            self.up_skips.append(LayerScale(c))
            self.decoders.append(nn.ModuleList([Block(cfg, c) for _ in range(cfg.decoder_depths[i])]))

        self.post_input_scale = LayerScale(c0)
        self.post_adapter_scale = LayerScale(c0)
        self.field_out = Block(cfg, c0)
        self.head = nn.Linear(c0, cfg.out_channels)
        self.blend_scale = nn.Parameter(torch.tensor(1.0))

        self.checkpointing = False
        self._init()

    def _block(self, blk: "Block", x: torch.Tensor, phase: int) -> torch.Tensor:
        if self.checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(blk, x, phase, use_reentrant=False)
        return blk(x, phase)

    def _init(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Start as identity on the proxy: zero residual, no history blend.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[3] = -4.0

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """features: [B, 16, H, W] (see features.py). Returns the head: [B, 4, H, W] (RGB residual, blend logit)."""
        cfg = self.cfg
        B, _, H, W = features.shape
        assert H % cfg.downsample == 0 and W % cfg.downsample == 0, (
            f"input {H}x{W} must be a multiple of {cfg.downsample}; pad with features.pad_to_field")
        phases = PhaseCounter()

        x = self.input_adapter(features.permute(0, 2, 3, 1))
        field = self._block(self.field_in, x, phases.take("field"))

        x = self.down_field(_pool(field))
        skips = []
        for i, blocks in enumerate(self.encoders):
            for blk in blocks:
                x = self._block(blk, x, phases.take(f"L{i}"))
            skips.append(x)
            x = self.downs[i](_pool(x))

        for blk in self.vit:
            x = self._block(blk, x, 0)

        for j, i in enumerate(reversed(range(cfg.levels))):
            x = _upsample(self.ups[j](x)) + self.up_skips[j](skips[i])
            for blk in self.decoders[j]:
                x = self._block(blk, x, phases.take(f"L{i}"))

        x = self.post_input_scale(_upsample(x)) + self.post_adapter_scale(field)
        x = self._block(self.field_out, x, phases.take("field"))
        return self.head(x).permute(0, 3, 1, 2)

    def compose(self, head: torch.Tensor, proxy: torch.Tensor, history: torch.Tensor | None) -> torch.Tensor:
        """docs/network.md "The head": neural = clamp(proxy + rgb/4); display = lerp(neural, history, weight)."""
        neural = (proxy + head[:, :3] / 4).clamp(0, 1)
        if history is None:
            return neural
        weight = (torch.sigmoid(head[:, 3:4]) * self.blend_scale).clamp(0, 1)
        return torch.lerp(neural, history, weight)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
