"""
data.py — Multi-asset data fetching and feature engineering
===========================================================
Features computed per bar:
  log_ret_1/5/15      short-term momentum at 1, 5, 15 bars
  obi_proxy           Order Book Imbalance proxy from OHLCV
                      (sign(C-O) * (C-L)/(H-L)) ∈ [-1, 1]
  realized_vol        Garman-Klass volatility estimator (rolling)
  hl_range            (H-L)/C — intrabar range normalised
  close_pos           (C-L)/(H-L) — close position in bar
  zscore_5/10/20      price z-score at 3 windows
  volume_ratio        volume / 20-bar rolling mean
  log_volume          log1p(volume)
  hour_sin/cos        cyclical hour encoding (intraday only)
  dow_sin/cos         cyclical day-of-week encoding

Target: next-bar log return (shifted -1, removed before returning features)

Regime labels (self-supervised, no look-ahead):
  0 = trending      (AR(1) autocorr > 0.2)
  1 = ranging       (|autocorr| ≤ 0.2, vol normal)
  2 = high_vol      (realized vol > 1.5× rolling baseline)
  3 = mean_reverting (AR(1) autocorr < -0.2)
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
import yfinance as yf
import torch
from torch.utils.data import Dataset
from typing import List, Tuple

from .model import ASSET_TYPE_IDX

# ── Interval / period mapping ─────────────────────────────────────────────────

YF_INTERVAL = {"10min": "15m", "1hr": "1h", "1day": "1d"}
YF_PERIOD   = {"15m": "60d",  "1h":  "2y", "1d":  "8y"}

# Bars per year for each horizon (used by Sharpe annualisation)
BARS_PER_YEAR = {"10min": 252 * 26,   # ~6 15-min bars/hr × 6.5hr × 252
                 "1hr":   252 * 7,
                 "1day":  252}

# ── Asset type classifier ─────────────────────────────────────────────────────

def infer_asset_type(ticker: str) -> str:
    t = ticker.upper()
    crypto_keywords = ["BTC", "ETH", "SOL", "DOT", "ADA", "AVAX", "MATIC",
                       "DOGE", "XRP", "BNB", "LINK", "UNI"]
    if any(k in t for k in crypto_keywords) or t.endswith("-USD") and len(t) > 7:
        return "crypto"
    commodity_keywords = ["GC=F", "SI=F", "HG=F", "CL=F", "NG=F", "ZC=F",
                          "GLD", "SLV", "CPER", "USO"]
    if any(k in t for k in commodity_keywords):
        return "commodity"
    forex_keywords = ["=X", "EUR", "GBP", "JPY", "AUD", "CHF", "CAD", "NZD"]
    if any(k in t for k in forex_keywords):
        return "forex"
    if t.startswith("POLY_"):
        return "prediction_market"
    return "equity"


# ── OBI proxy ─────────────────────────────────────────────────────────────────

def obi_proxy(df: pd.DataFrame) -> pd.Series:
    """
    Order Book Imbalance proxy from OHLCV.
    Without L2 data, the closest intrabar proxy is:
        direction  = sign(close - open)     — who won the bar
        bar_fill   = (close - low) / (high - low)  — how high close ended
    OBI_proxy = direction × bar_fill  ∈ [-1, +1]
    +1 = strong buy pressure (bull bar, closed near high)
    -1 = strong sell pressure (bear bar, closed near low)
    """
    bar_range   = (df["high"] - df["low"]).clip(lower=1e-9)
    bar_fill    = (df["close"] - df["low"]) / bar_range
    direction   = np.sign(df["close"] - df["open"])
    return (direction * bar_fill).rename("obi_proxy")


# ── Garman-Klass volatility estimator ────────────────────────────────────────

def garman_klass_vol(df: pd.DataFrame, window: int = 10) -> pd.Series:
    """
    More efficient than close-to-close vol; uses full OHLC information.
    σ²_GK = 0.5·(ln H/L)² − (2ln2−1)·(ln C/O)²
    """
    log_hl = np.log(df["high"] / df["low"].clip(lower=1e-9))
    log_co = np.log(df["close"] / df["open"].clip(lower=1e-9))
    gk     = 0.5 * log_hl ** 2 - (2 * np.log(2) - 1) * log_co ** 2
    rv     = gk.rolling(window).mean().apply(lambda v: np.sqrt(max(v, 0)))
    return rv.rename("realized_vol")


# ── Regime labels (self-supervised, no look-ahead) ────────────────────────────

def compute_regime_labels(log_returns: np.ndarray, window: int = 20) -> np.ndarray:
    """
    Derive regime label for each bar using only past data.
    Priority: high_vol → trending → mean_reverting → ranging (default)
    """
    n      = len(log_returns)
    labels = np.ones(n, dtype=np.int64)   # default: ranging

    for t in range(window * 2, n):
        r_win  = log_returns[t - window : t]
        r_base = log_returns[max(0, t - window * 3) : t]
        rv     = r_win.std()  + 1e-9
        rv_bg  = r_base.std() + 1e-9

        if rv > 1.5 * rv_bg:
            labels[t] = 2  # high_vol
            continue

        autocorr = float(np.corrcoef(r_win[:-1], r_win[1:])[0, 1]) if len(r_win) >= 4 else 0.0

        if autocorr > 0.2:
            labels[t] = 0   # trending
        elif autocorr < -0.2:
            labels[t] = 3   # mean_reverting
        # else labels[t] = 1 (ranging, already set)

    return labels


# ── OHLCV normalization helpers ───────────────────────────────────────────────

def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = ["_".join([str(c) for c in col if c]).strip("_").lower()
                      for col in df.columns]
    else:
        df.columns = [str(c).lower() for c in df.columns]
    return df


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    df = _flatten_columns(df)
    mapping = {}
    for want in ["open", "high", "low", "close", "adj close", "volume"]:
        for col in df.columns:
            if want in col:
                mapping[col] = want
                break
    df = df.rename(columns=mapping)
    if "adj close" in df.columns:
        df["close"] = df["adj close"]
    keep = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
    return df[keep].sort_index().dropna()


# ── Data fetching ─────────────────────────────────────────────────────────────

def fetch_asset(ticker: str, horizon: str = "1day", data_dir: str = "data") -> pd.DataFrame:
    """Fetch OHLCV for a single asset at the requested horizon; cache to parquet."""
    os.makedirs(data_dir, exist_ok=True)
    interval = YF_INTERVAL.get(horizon, horizon)
    period   = YF_PERIOD.get(interval, "2y")
    safe     = ticker.replace("=", "").replace("^", "").replace("/", "-")
    cache    = os.path.join(data_dir, f"{safe}_{interval}.parquet")

    if os.path.exists(cache):
        return _normalize_ohlcv(pd.read_parquet(cache))

    raw = yf.download(ticker, period=period, interval=interval,
                      auto_adjust=False, progress=False)
    if raw is None or raw.empty:
        raise RuntimeError(f"No data returned for {ticker}")
    if hasattr(raw.index, "tz") and raw.index.tz is not None:
        raw.index = raw.index.tz_localize(None)

    df = _normalize_ohlcv(raw)
    df.to_parquet(cache)
    return df


# ── Feature engineering ───────────────────────────────────────────────────────

# Canonical feature column order (used to locate realized_vol by index)
FEATURE_COLS_BASE = [
    "log_ret_1", "log_ret_5", "log_ret_15",
    "obi_proxy",
    "realized_vol",
    "hl_range", "close_pos",
    "zscore_5", "zscore_10", "zscore_20",
]
REALIZED_VOL_IDX = FEATURE_COLS_BASE.index("realized_vol")   # = 4


def build_features(df: pd.DataFrame, horizon: str = "1day") -> pd.DataFrame:
    """
    Compute all model input features from an OHLCV DataFrame.
    Returns a DataFrame where columns = features + 'target_ret'.
    target_ret is next-bar log return (for training only; NaN on last row).
    """
    feat = pd.DataFrame(index=df.index)

    log_ret = np.log(df["close"] / df["close"].shift(1).clip(lower=1e-9))
    feat["log_ret_1"]  = log_ret
    feat["log_ret_5"]  = np.log(df["close"] / df["close"].shift(5).clip(lower=1e-9))
    feat["log_ret_15"] = np.log(df["close"] / df["close"].shift(15).clip(lower=1e-9))

    feat["obi_proxy"]  = obi_proxy(df)

    vol_win = {"10min": 6, "1hr": 12, "1day": 10}.get(horizon, 10)
    feat["realized_vol"] = garman_klass_vol(df, window=vol_win)

    feat["hl_range"]  = (df["high"] - df["low"]) / df["close"].clip(lower=1e-9)
    feat["close_pos"] = (df["close"] - df["low"]) / (
        (df["high"] - df["low"]).clip(lower=1e-9))

    for w in [5, 10, 20]:
        mu  = df["close"].rolling(w).mean()
        sig = df["close"].rolling(w).std().clip(lower=1e-9)
        feat[f"zscore_{w}"] = (df["close"] - mu) / sig

    if "volume" in df.columns:
        vol_ma = df["volume"].rolling(20).mean().clip(lower=1e-9)
        feat["volume_ratio"] = df["volume"] / vol_ma
        feat["log_volume"]   = np.log1p(df["volume"])

    # Cyclical time encoding
    if horizon in ("10min", "1hr") and hasattr(df.index, "hour"):
        feat["hour_sin"] = np.sin(2 * np.pi * df.index.hour / 24)
        feat["hour_cos"] = np.cos(2 * np.pi * df.index.hour / 24)
    dow = df.index.dayofweek
    feat["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    feat["dow_cos"] = np.cos(2 * np.pi * dow / 7)

    # Next-bar target (NaN on last row — excluded by dropna)
    feat["target_ret"] = log_ret.shift(-1)

    return feat.dropna()


# ── Dataset ───────────────────────────────────────────────────────────────────

class MultiAssetDataset(Dataset):
    """
    Sliding-window dataset over multiple assets.

    Each sample:
        x            Tensor [n_features, seq_len]  — input feature sequence
        y            Tensor [seq_len]               — log returns (inc. next bar)
        regime       Tensor [seq_len]  int64        — regime label per bar
        asset_type   Tensor []         int64        — asset type index
    """

    def __init__(self, tickers: List[str], horizon: str = "1day",
                 seq_len: int = 128, data_dir: str = "data", stride: int = 4):
        self.seq_len = seq_len
        self.samples: List[Tuple] = []

        for ticker in tickers:
            try:
                raw  = fetch_asset(ticker, horizon, data_dir)
                feat = build_features(raw, horizon)
            except Exception as e:
                print(f"[WARN] {ticker} skipped: {e}")
                continue

            atype     = ASSET_TYPE_IDX.get(infer_asset_type(ticker), 0)
            log_rets  = feat["log_ret_1"].values.astype(np.float64)
            regime    = compute_regime_labels(log_rets)

            feat_cols = [c for c in feat.columns if c != "target_ret"]
            X = feat[feat_cols].values.astype(np.float32)   # [T, F]
            y = feat["target_ret"].values.astype(np.float32) # [T]

            for start in range(0, len(X) - seq_len - 1, stride):
                end = start + seq_len
                self.samples.append((
                    X[start:end].T,          # [F, seq_len]
                    y[start:end],            # [seq_len]
                    regime[start:end],       # [seq_len]
                    atype,
                ))

        if not self.samples:
            raise RuntimeError("No samples — check tickers / horizon / data availability.")
        print(f"MultiAssetDataset: {len(self.samples):,} windows | "
              f"{len(tickers)} tickers | horizon={horizon} | seq_len={seq_len}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        x, y, regime, atype = self.samples[idx]
        return (
            torch.from_numpy(x),
            torch.from_numpy(y),
            torch.from_numpy(regime),
            torch.tensor(atype, dtype=torch.long),
        )
