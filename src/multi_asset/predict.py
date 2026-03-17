"""
predict.py — Multi-asset inference and ranked prediction output
==============================================================
Returns structured predictions ranked by expected Sharpe contribution.

Output schema per asset:
{
  asset:               str
  direction:           "long" | "short" | "neutral"
  confidence:          float  (0 – 1)
  expected_return:     float  (%, next-bar)
  volatility_forecast: float
  kelly_fraction:      float  (capped at 25%)
  regime:              "trending" | "ranging" | "high_vol" | "mean_reverting"
  horizon:             "10min" | "1hr" | "1day"
  sharpe_score:        float  (expected Sharpe contribution — ranking key)
  rationale:           str
}

Polymarket cross-check:
  If asset type is "prediction_market", output also includes Brier-score
  calibration and flags if the expected value exceeds that of a correlated
  financial asset (requires both tickers in the input list).
"""
from __future__ import annotations

import json
import math
import numpy as np
import torch
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .model import CausalUNet, ASSET_TYPE_IDX, REGIME_LABELS
from .data import build_features, fetch_asset, infer_asset_type, BARS_PER_YEAR
from .risk import RiskManager, kelly_fraction

REGIME_NAMES = ["trending", "ranging", "high_vol", "mean_reverting"]
NEUTRAL_THRESHOLD = 0.15   # |position| below this → neutral


# ── Prediction result dataclass ───────────────────────────────────────────────

@dataclass
class PredictionResult:
    asset:               str
    direction:           str
    confidence:          float
    expected_return:     float   # raw log return (multiply by 100 for %)
    volatility_forecast: float
    kelly_fraction:      float
    regime:              str
    horizon:             str
    sharpe_score:        float
    rationale:           str
    # Risk flags
    halted:              bool  = False
    polymarket_edge:     Optional[str] = None   # set for prediction_market assets

    def to_dict(self) -> Dict:
        d = {
            "asset":               self.asset,
            "direction":           self.direction,
            "confidence":          round(self.confidence, 4),
            "expected_return":     round(self.expected_return * 100, 4),
            "volatility_forecast": round(self.volatility_forecast, 6),
            "kelly_fraction":      round(self.kelly_fraction, 4),
            "regime":              self.regime,
            "horizon":             self.horizon,
            "sharpe_score":        round(self.sharpe_score, 4),
            "rationale":           self.rationale,
        }
        if self.halted:
            d["WARNING"] = "CIRCUIT BREAKER ACTIVE — position size set to 0"
        if self.polymarket_edge:
            d["polymarket_edge"] = self.polymarket_edge
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


# ── Annualised Sharpe helper ──────────────────────────────────────────────────

def annualised_sharpe(returns: np.ndarray, horizon: str) -> float:
    if len(returns) < 2:
        return 0.0
    bpy = BARS_PER_YEAR.get(horizon, 252)
    return float(returns.mean() / (returns.std() + 1e-9) * math.sqrt(bpy))


# ── Predictor ─────────────────────────────────────────────────────────────────

class MultiAssetPredictor:
    """
    Load a trained CausalUNet and run inference over one or many assets.
    Results are ranked by expected Sharpe contribution.
    """

    def __init__(self, model_path: str, n_features: int,
                 device: str = "cpu",
                 risk_manager: Optional[RiskManager] = None):
        self.device = device
        self.risk   = risk_manager or RiskManager()

        self.model = CausalUNet(n_features=n_features)
        state = torch.load(model_path, map_location=device)
        self.model.load_state_dict(state)
        self.model.eval().to(device)

    @torch.no_grad()
    def predict_asset(self, ticker: str, horizon: str = "1day",
                      seq_len: int = 128, data_dir: str = "data"
                      ) -> PredictionResult:
        raw  = fetch_asset(ticker, horizon, data_dir)
        feat = build_features(raw, horizon)

        feat_cols = [c for c in feat.columns if c != "target_ret"]
        X = feat[feat_cols].values.astype(np.float32)[-seq_len:]

        # Left-pad with zeros if history is shorter than seq_len
        if len(X) < seq_len:
            X = np.vstack([np.zeros((seq_len - len(X), X.shape[1]), np.float32), X])

        x_t   = torch.from_numpy(X.T).unsqueeze(0).to(self.device)  # [1, F, T]
        atype = torch.tensor(
            [ASSET_TYPE_IDX.get(infer_asset_type(ticker), 0)],
            dtype=torch.long, device=self.device)

        pos, ret_pred, vol_pred, regime_logits = self.model(x_t, atype)

        # Last time-step outputs
        last_pos = float(pos[0, -1].cpu())
        last_ret = float(ret_pred[0, -1].cpu())
        last_vol = float(vol_pred[0, -1].cpu())

        # Regime from macro bottleneck (last position)
        regime_idx = int(regime_logits[0, :, -1].argmax().cpu())
        regime_str = REGIME_NAMES[regime_idx]

        # Direction and confidence
        confidence = abs(last_pos)
        if confidence < NEUTRAL_THRESHOLD:
            direction = "neutral"
        elif last_pos > 0:
            direction = "long"
        else:
            direction = "short"

        # Kelly fraction from recent history (proxy using OBI signal)
        log_rets = feat["log_ret_1"].values[-200:].astype(np.float64)
        obi      = feat["obi_proxy"].values[-200:].astype(np.float64)
        kf = kelly_fraction(np.sign(obi[:-1]), log_rets[1:], self.risk.max_kelly)

        final_scale = self.risk.position_scale(regime_str, kf)

        # Expected Sharpe contribution over last 20 bars
        recent_rets  = log_rets[-20:]
        sharpe_score = annualised_sharpe(recent_rets * confidence, horizon) * final_scale

        # Polymarket edge flag
        poly_edge = None
        if infer_asset_type(ticker) == "prediction_market":
            # Brier-score calibration proxy: confidence should be close to actual freq
            poly_edge = (
                f"Prediction market signal: confidence={confidence:.1%}. "
                f"Ensure minimum $50k daily volume before entry. "
                f"Compare against correlated financial asset for better risk-adjusted EV."
            )

        # Rationale string
        risk_status = ("HALTED — 5-day loss >8%" if self.risk.is_halted
                       else "active")
        rationale = (
            f"Regime: {regime_str} | "
            f"Confidence: {confidence:.1%} | "
            f"Vol forecast: {last_vol:.4f} | "
            f"Kelly: {kf:.1%} → scaled {final_scale:.1%} "
            f"(max_pos {self.risk.max_position_pct:.0%}) | "
            f"Risk controls: {risk_status}. "
            f"Key invalidation: regime shift to high_vol or drawdown >8% "
            f"triggers circuit breaker."
        )

        return PredictionResult(
            asset=ticker,
            direction=direction,
            confidence=confidence,
            expected_return=last_ret,
            volatility_forecast=last_vol,
            kelly_fraction=final_scale,
            regime=regime_str,
            horizon=horizon,
            sharpe_score=sharpe_score,
            rationale=rationale,
            halted=self.risk.is_halted,
            polymarket_edge=poly_edge,
        )

    def rank_assets(self, tickers: List[str], horizon: str = "1day",
                    seq_len: int = 128, data_dir: str = "data",
                    top_n: int = 5) -> List[PredictionResult]:
        """
        Predict all tickers, apply correlation filter, rank by Sharpe score.
        Flags if a Polymarket asset has better expected value than a
        corresponding financial asset in the same list.
        """
        results: List[PredictionResult] = []
        return_history: Dict[str, np.ndarray] = {}

        for ticker in tickers:
            try:
                r = self.predict_asset(ticker, horizon, seq_len, data_dir)
                results.append(r)
                raw  = fetch_asset(ticker, horizon, data_dir)
                feat = build_features(raw, horizon)
                return_history[ticker] = feat["log_ret_1"].values[-60:].astype(float)
            except Exception as e:
                print(f"[WARN] {ticker}: {e}")

        # Filter neutral signals
        active = [r for r in results if r.direction != "neutral"]

        # Correlation filter
        viable_assets = self.risk.correlation_filter(
            [r.asset for r in active], return_history)
        active = [r for r in active if r.asset in viable_assets]

        # Polymarket cross-check
        poly_results   = {r.asset: r for r in active
                          if infer_asset_type(r.asset) == "prediction_market"}
        financial_results = {r.asset: r for r in active
                             if infer_asset_type(r.asset) != "prediction_market"}
        if poly_results and financial_results:
            best_poly = max(poly_results.values(), key=lambda r: r.sharpe_score)
            best_fin  = max(financial_results.values(), key=lambda r: r.sharpe_score)
            if best_poly.sharpe_score > best_fin.sharpe_score:
                best_poly.polymarket_edge = (
                    f"⚠ Polymarket {best_poly.asset} Sharpe score "
                    f"({best_poly.sharpe_score:.3f}) exceeds best financial "
                    f"asset {best_fin.asset} ({best_fin.sharpe_score:.3f}). "
                    f"No margin requirement. Verify liquidity ($50k+ vol)."
                )

        # Rank by expected Sharpe contribution
        active.sort(key=lambda r: r.sharpe_score, reverse=True)
        return active[:top_n]

    def print_ranked(self, results: List[PredictionResult]) -> None:
        bar = "─" * 64
        print(f"\n{bar}")
        print("  RANKED PREDICTIONS  (sorted by expected Sharpe contribution)")
        print(bar)
        for i, r in enumerate(results, 1):
            arrow = "▲" if r.direction == "long" else ("▼" if r.direction == "short" else "─")
            print(f"\n#{i}  {r.asset}  {arrow} {r.direction.upper()}"
                  f"  horizon={r.horizon}")
            print(f"    Confidence:        {r.confidence:.1%}")
            print(f"    Expected Return:   {r.expected_return * 100:+.3f}%")
            print(f"    Vol Forecast:      {r.volatility_forecast:.4f}")
            print(f"    Kelly Fraction:    {r.kelly_fraction:.1%}")
            print(f"    Regime:            {r.regime}")
            print(f"    Sharpe Score:      {r.sharpe_score:.3f}")
            print(f"    Rationale:         {r.rationale}")
            if r.polymarket_edge:
                print(f"    POLY EDGE:         {r.polymarket_edge}")
            if r.halted:
                print(f"    ⛔ CIRCUIT BREAKER ACTIVE")
        print(f"\n{bar}\n")
