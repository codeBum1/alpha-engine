"""
risk.py — Kelly Criterion and Portfolio Risk Management
=======================================================
Kelly Criterion:
    f* = (b·p − q) / b
    b = avg_win / avg_loss   (odds ratio)
    p = win probability
    q = 1 − p
    Capped at max_kelly (default 25%) to avoid overbetting.

RiskManager controls:
    - Max position per asset (default 10% of portfolio)
    - 5-day rolling drawdown circuit breaker (default 8%)
    - Correlation filter: no >3 assets with pairwise corr >0.7 simultaneously
    - Regime gate: 50% position reduction in high-vol regime
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List


def kelly_fraction(
    positions: np.ndarray,
    returns:   np.ndarray,
    max_kelly: float = 0.25,
    window:    int   = 100,
) -> float:
    """
    Estimate Kelly fraction from recent PnL history.
    positions: predicted signed positions (used as proxies for bets taken)
    returns:   realized log returns for those bars
    """
    n   = min(window, len(positions), len(returns))
    pnl = positions[-n:] * returns[-n:]

    wins   = pnl[pnl > 0]
    losses = pnl[pnl < 0]

    if len(wins) < 5 or len(losses) < 5:
        return 0.0

    p       = len(wins) / (len(wins) + len(losses))
    avg_win  = float(wins.mean())
    avg_loss = float(abs(losses.mean()))
    b        = avg_win / (avg_loss + 1e-9)

    kelly = (b * p - (1.0 - p)) / (b + 1e-9)
    return float(np.clip(kelly, 0.0, max_kelly))


@dataclass
class RiskManager:
    """Portfolio-level risk controls applied at inference time."""

    max_position_pct:  float = 0.10   # max fraction of portfolio per asset
    max_drawdown_halt: float = 0.08   # 5-day rolling loss to halt trading
    max_corr_assets:   int   = 3      # max highly-correlated assets held simultaneously
    corr_threshold:    float = 0.70   # pairwise correlation threshold
    regime_vol_scale:  float = 0.50   # position scale-down in high-vol regime
    max_kelly:         float = 0.25   # Kelly fraction cap

    _pnl_history: List[float] = field(default_factory=list, repr=False)

    def update(self, daily_pnl: float) -> None:
        """Record a daily PnL observation (used for circuit breaker)."""
        self._pnl_history.append(daily_pnl)

    def reset_halt(self) -> None:
        self._pnl_history.clear()

    @property
    def is_halted(self) -> bool:
        """True if 5-day rolling loss exceeds max_drawdown_halt."""
        if len(self._pnl_history) < 5:
            return False
        return sum(self._pnl_history[-5:]) < -self.max_drawdown_halt

    def position_scale(self, regime: str, kelly: float) -> float:
        """
        Compute the final position scale for a single asset.
        Returns 0.0 if circuit breaker is tripped.
        """
        if self.is_halted:
            return 0.0
        scale = min(kelly, self.max_position_pct)
        if regime == "high_vol":
            scale *= self.regime_vol_scale
        return float(np.clip(scale, 0.0, self.max_position_pct))

    def correlation_filter(
        self,
        assets:         List[str],
        return_history: Dict[str, np.ndarray],
        horizon:        int = 20,
    ) -> List[str]:
        """
        Greedy correlation filter.
        Removes assets that would add a 4th member to any cluster
        of assets with pairwise correlation > corr_threshold.
        """
        if len(assets) <= self.max_corr_assets:
            return assets

        # Only keep assets we have return data for
        valid  = [a for a in assets if a in return_history
                  and len(return_history[a]) >= horizon]
        if len(valid) < 2:
            return assets

        mat    = np.column_stack([return_history[a][-horizon:] for a in valid])
        corr   = np.corrcoef(mat.T)

        kept: List[str] = []
        for i, asset in enumerate(valid):
            high_corr_count = sum(
                1 for k in kept
                if corr[i, valid.index(k)] > self.corr_threshold
            )
            if high_corr_count < self.max_corr_assets:
                kept.append(asset)

        return kept
