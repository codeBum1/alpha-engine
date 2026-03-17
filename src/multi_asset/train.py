"""
train.py — Training loop for CausalUNet multi-asset model
=========================================================
Loss composition:
  Sharpe ratio  (primary, weight α=0.50)
  Sortino ratio (secondary, weight β=0.30)  — penalises downside variance more
  Regime CE     (auxiliary, weight γ=0.10)  — self-supervised regime labels
  Asymmetric DD (crypto only, weight δ=0.50) — extra drawdown penalty

Asset-specific treatment:
  crypto   → asymmetric_loss replaces standard Sharpe/Sortino
  equities → standard Sharpe + Sortino
  commodities/forex → standard Sharpe + Sortino

Gradient clipping at 1.0 to stabilise training.
Mixed-precision (AMP) used when CUDA available.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Dict

from .model import CausalUNet, ASSET_TYPE_IDX
from .data import REALIZED_VOL_IDX


# ── Loss functions ────────────────────────────────────────────────────────────

def sharpe_loss(positions: torch.Tensor, log_returns: torch.Tensor,
                eps: float = 1e-6) -> torch.Tensor:
    """
    Differentiable Sharpe ratio loss.
    PnL[t] = position[t-1] × log_return[t]   (1-bar delay, no look-ahead)
    Minimise −Sharpe = −E[PnL] / std(PnL)
    """
    pnl      = positions[:, :-1] * log_returns[:, 1:]   # [B, T-1]
    mean_pnl = pnl.mean(dim=-1)
    std_pnl  = pnl.std(dim=-1) + eps
    return -(mean_pnl / std_pnl).mean()


def sortino_loss(positions: torch.Tensor, log_returns: torch.Tensor,
                 eps: float = 1e-6) -> torch.Tensor:
    """
    Differentiable Sortino ratio loss.
    Downside deviation only (clamp upside to 0 before std computation).
    """
    pnl          = positions[:, :-1] * log_returns[:, 1:]
    mean_pnl     = pnl.mean(dim=-1)
    downside_std = torch.clamp(pnl, max=0.0).pow(2).mean(dim=-1).sqrt() + eps
    return -(mean_pnl / downside_std).mean()


def asymmetric_loss(positions: torch.Tensor, log_returns: torch.Tensor,
                    dd_weight: float = 2.0, eps: float = 1e-6) -> torch.Tensor:
    """
    Crypto-specific loss: Sharpe + heavier drawdown penalty.
    Large negative PnL events are penalised quadratically (×dd_weight).
    """
    pnl         = positions[:, :-1] * log_returns[:, 1:]
    mean_pnl    = pnl.mean(dim=-1)
    std_pnl     = pnl.std(dim=-1) + eps
    sharpe_term = (mean_pnl / std_pnl).mean()
    dd_term     = torch.clamp(pnl, max=0.0).pow(2).mean()
    return -sharpe_term + dd_weight * dd_term


# ── Training epoch ────────────────────────────────────────────────────────────

def train_one_epoch(
    model:     CausalUNet,
    loader:    DataLoader,
    optimizer: torch.optim.Optimizer,
    device:    str,
    alpha:     float = 0.50,   # Sharpe weight
    beta:      float = 0.30,   # Sortino weight
    gamma:     float = 0.10,   # Regime classification weight
    use_amp:   bool  = True,
) -> Dict[str, float]:
    model.train()
    use_amp = use_amp and device == "cuda"
    scaler  = torch.cuda.amp.GradScaler(enabled=use_amp)

    total_loss   = 0.0
    total_sharpe = 0.0
    n_batches    = 0

    for x, y, regime, atype in loader:
        x, y, regime, atype = (x.to(device), y.to(device),
                                regime.to(device), atype.to(device))

        with torch.autocast(device_type=device, dtype=torch.float16,
                            enabled=use_amp):
            pos, ret_pred, vol_pred, regime_logits = model(x, atype)

            # Split crypto vs non-crypto samples
            crypto_mask = (atype == ASSET_TYPE_IDX["crypto"])

            losses = []

            if crypto_mask.any():
                losses.append(0.5 * asymmetric_loss(pos[crypto_mask],
                                                     y[crypto_mask]))
            if (~crypto_mask).any():
                losses.append(alpha * sharpe_loss(pos[~crypto_mask],
                                                   y[~crypto_mask]))
                losses.append(beta  * sortino_loss(pos[~crypto_mask],
                                                    y[~crypto_mask]))

            # Regime classification loss
            # regime_logits: [B, 4, T//8]  → downsample labels to match
            rT     = regime_logits.shape[-1]
            step   = max(1, regime.shape[1] // rT)
            center = step // 2
            # Take centre of each macro window as representative label
            regime_down = regime[:, center::step][:, :rT]
            losses.append(gamma * F.cross_entropy(regime_logits, regime_down))

            loss = sum(losses)

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        # Track training Sharpe as diagnostic metric
        with torch.no_grad():
            pnl = pos[:, :-1] * y[:, 1:]
            tr_sharpe = (pnl.mean(dim=-1) /
                         (pnl.std(dim=-1) + 1e-6)).mean().item()

        total_loss   += loss.item()
        total_sharpe += tr_sharpe
        n_batches    += 1

    n = max(n_batches, 1)
    return {"loss": total_loss / n, "sharpe": total_sharpe / n}


# ── Validation ────────────────────────────────────────────────────────────────

def evaluate(model: CausalUNet, loader: DataLoader,
             device: str) -> Dict[str, float]:
    model.eval()
    total_sharpe  = 0.0
    total_sortino = 0.0
    n_batches     = 0

    with torch.no_grad():
        for x, y, regime, atype in loader:
            x, y, atype = x.to(device), y.to(device), atype.to(device)
            pos, _, _, _ = model(x, atype)

            pnl          = pos[:, :-1] * y[:, 1:]
            sharpe       = (pnl.mean(-1) / (pnl.std(-1) + 1e-6)).mean().item()
            downside_std = torch.clamp(pnl, max=0).pow(2).mean(-1).sqrt() + 1e-6
            sortino      = (pnl.mean(-1) / downside_std).mean().item()

            total_sharpe  += sharpe
            total_sortino += sortino
            n_batches     += 1

    n = max(n_batches, 1)
    return {"sharpe": total_sharpe / n, "sortino": total_sortino / n}
