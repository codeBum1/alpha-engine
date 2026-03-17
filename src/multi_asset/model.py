"""
model.py — Strictly-Causal 1D U-Net for Multi-Asset Forecasting
================================================================
Architecture:
  - CausalConv1d: left-pad only, zero future leakage guaranteed
  - EncoderBlock: causal residual conv → causal 2x downsample (stride-2 slice)
  - RegimeBottleneck: parallel dilated causal convs + asset-type conditioning
    → latent regime logits (trending / ranging / high-vol / mean-reverting)
  - DecoderBlock: nearest upsample → skip concat → causal residual conv
  - MultiOutputHead: position ∈ [-1,1], expected_return, vol_forecast

No future information is used at any point in the forward pass.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple

# ── Asset and regime registries ───────────────────────────────────────────────

ASSET_TYPES = ["crypto", "equity", "commodity", "forex", "prediction_market"]
ASSET_TYPE_IDX: dict[str, int] = {k: i for i, k in enumerate(ASSET_TYPES)}
REGIME_LABELS = ["trending", "ranging", "high_vol", "mean_reverting"]


# ── Causal convolution primitives ─────────────────────────────────────────────

class CausalConv1d(nn.Module):
    """Left-padded 1D convolution — strictly causal."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int,
                 dilation: int = 1, bias: bool = True):
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size,
                              dilation=dilation, padding=0, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.left_pad, 0)))


def _gn(ch: int) -> nn.GroupNorm:
    """GroupNorm with safe group count."""
    return nn.GroupNorm(min(8, ch), ch)


class CausalResBlock(nn.Module):
    """Causal residual block: two CausalConv1d + GroupNorm + GELU + skip."""

    def __init__(self, ch: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        self.conv1 = CausalConv1d(ch, ch, kernel_size, dilation)
        self.conv2 = CausalConv1d(ch, ch, kernel_size, dilation)
        self.norm1 = _gn(ch)
        self.norm2 = _gn(ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.gelu(h + x)


# ── Encoder / Decoder blocks ──────────────────────────────────────────────────

class EncoderBlock(nn.Module):
    """
    Causal encoder: channel projection → residual block → causal 2x downsample.
    Returns (downsampled, skip) where skip is at the original resolution.
    """

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3):
        super().__init__()
        self.proj = CausalConv1d(in_ch, out_ch, kernel_size=1)
        self.norm = _gn(out_ch)
        self.res  = CausalResBlock(out_ch, kernel_size)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h    = F.gelu(self.norm(self.proj(x)))
        h    = self.res(h)
        skip = h                    # [B, out_ch, T]
        down = h[:, :, ::2]         # causal stride-2 slice → [B, out_ch, T//2]
        return down, skip


class DecoderBlock(nn.Module):
    """
    Causal decoder: nearest upsample → concat skip → channel proj → residual block.
    Nearest-neighbor upsample is causal: position t only uses encoded[t//2].
    """

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, kernel_size: int = 3):
        super().__init__()
        self.proj = CausalConv1d(in_ch + skip_ch, out_ch, kernel_size=1)
        self.norm = _gn(out_ch)
        self.res  = CausalResBlock(out_ch, kernel_size)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[2], mode='nearest')
        x = torch.cat([x, skip], dim=1)
        h = F.gelu(self.norm(self.proj(x)))
        return self.res(h)


# ── Regime-aware bottleneck ───────────────────────────────────────────────────

class RegimeBottleneck(nn.Module):
    """
    Parallel dilated causal convs (dilation 1, 2, 4, 8) give a wide receptive
    field without violating causality.  Asset-type conditioning is injected as a
    learned embedding broadcast across time.

    Outputs:
        features      [B, out_ch, T]   — fed to decoder
        regime_logits [B, 4, T]        — one of: trending/ranging/high_vol/mean_reverting
    """

    def __init__(self, in_ch: int, out_ch: int, n_regimes: int = 4,
                 asset_embed_dim: int = 32):
        super().__init__()
        self.d1 = CausalConv1d(in_ch, out_ch, kernel_size=3, dilation=1)
        self.d2 = CausalConv1d(in_ch, out_ch, kernel_size=3, dilation=2)
        self.d4 = CausalConv1d(in_ch, out_ch, kernel_size=3, dilation=4)
        self.d8 = CausalConv1d(in_ch, out_ch, kernel_size=3, dilation=8)
        self.merge = CausalConv1d(out_ch * 4, out_ch, kernel_size=1)
        self.norm  = _gn(out_ch)

        self.asset_embed = nn.Embedding(len(ASSET_TYPES), asset_embed_dim)
        self.asset_proj  = nn.Linear(asset_embed_dim, out_ch)

        self.regime_head = nn.Sequential(
            CausalConv1d(out_ch, 64, kernel_size=1),
            nn.GELU(),
            CausalConv1d(64, n_regimes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor,
                asset_type: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = torch.cat([self.d1(x), self.d2(x), self.d4(x), self.d8(x)], dim=1)
        h = F.gelu(self.norm(self.merge(h)))

        # Asset-type conditioning: [B, out_ch] → broadcast over T
        asset_emb = self.asset_proj(self.asset_embed(asset_type))  # [B, out_ch]
        h = h + asset_emb.unsqueeze(-1)

        regime_logits = self.regime_head(h)   # [B, 4, T]
        return h, regime_logits


# ── Multi-output prediction head ──────────────────────────────────────────────

class MultiOutputHead(nn.Module):
    """
    From decoder features → three per-timestep outputs:
      position    ∈ [-1, 1]   signed bet size (>0 long, <0 short)
      ret_pred    ∈ ℝ         expected log return
      vol_pred    ∈ (0, ∞)    volatility forecast (always positive)
    """

    def __init__(self, in_ch: int, hidden: int = 64):
        super().__init__()
        self.shared = nn.Sequential(
            CausalConv1d(in_ch, hidden, kernel_size=3),
            nn.GELU(),
        )
        self.pos_head = nn.Sequential(
            CausalConv1d(hidden, 1, kernel_size=1),
            nn.Tanh(),
        )
        self.ret_head = CausalConv1d(hidden, 1, kernel_size=1)
        self.vol_head = nn.Sequential(
            CausalConv1d(hidden, 1, kernel_size=1),
            nn.Softplus(),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h       = self.shared(x)
        pos     = self.pos_head(h).squeeze(1)   # [B, T]
        ret_out = self.ret_head(h).squeeze(1)   # [B, T]
        vol_out = self.vol_head(h).squeeze(1)   # [B, T]
        return pos, ret_out, vol_out


# ── Full Causal U-Net ─────────────────────────────────────────────────────────

class CausalUNet(nn.Module):
    """
    Strictly-causal 1D U-Net backbone.

    Input:  x          [B, n_features, T]
            asset_type [B]  — integer index into ASSET_TYPES

    Output:
        position      [B, T]     ∈ [-1, 1]  — signed position / bet size
        ret_pred      [B, T]                — expected log return
        vol_pred      [B, T]     > 0        — volatility forecast
        regime_logits [B, 4, T//2^n_levels] — regime classification logits

    Scales (with n_levels=3):
        T  →  T/2 (micro)  →  T/4 (meso)  →  T/8 (macro / bottleneck)
    """

    def __init__(self, n_features: int, base_ch: int = 64,
                 n_levels: int = 3, kernel_size: int = 3, n_regimes: int = 4):
        super().__init__()
        self.n_levels = n_levels

        self.input_proj = CausalConv1d(n_features, base_ch, kernel_size=1)

        ch = base_ch
        enc_channels: List[int] = [ch]

        self.encoders = nn.ModuleList()
        for _ in range(n_levels):
            out_ch = ch * 2
            self.encoders.append(EncoderBlock(ch, out_ch, kernel_size))
            ch = out_ch
            enc_channels.append(ch)

        self.bottleneck = RegimeBottleneck(ch, ch * 2, n_regimes)
        ch = ch * 2

        self.decoders = nn.ModuleList()
        for i in range(n_levels - 1, -1, -1):
            skip_ch = enc_channels[i + 1]
            out_ch  = skip_ch
            self.decoders.append(DecoderBlock(ch, skip_ch, out_ch, kernel_size))
            ch = out_ch

        self.head = MultiOutputHead(ch)

    def forward(self, x: torch.Tensor,
                asset_type: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = F.gelu(self.input_proj(x))

        skips = []
        for enc in self.encoders:
            h, skip = enc(h)
            skips.append(skip)

        h, regime_logits = self.bottleneck(h, asset_type)

        for dec, skip in zip(self.decoders, reversed(skips)):
            h = dec(h, skip)

        position, ret_pred, vol_pred = self.head(h)
        return position, ret_pred, vol_pred, regime_logits
