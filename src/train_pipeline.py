#!/usr/bin/env python3
"""
Crypto Forecaster — State-of-the-Art Edition (GPU/CPU adaptive, Orca)

Pipeline:
  - OHLCV via yfinance + macro context (Gold, SPX, Bonds, VIX)
  - Feature engineering: technical indicators, GARCH(1,1) vol, FFT spectral
    features, ATR, OBV, rolling stats, lagged returns
  - Vol-adjusted target: y = next_ret / GARCH_conditional_vol
  - Embargoed walk-forward OOF evaluation (5 folds)
  - 5 base models: XGBoost | ResMLPRegressor | GRU | UNet1D | Transformer
  - Ridge stacking meta-model on OOF predictions
  - Calibrated uncertainty bands from OOF residual quantiles
  - GPU/AMP-aware training (falls back to CPU cleanly)
  - Final refit on 3-year rolling window + 30-day recursive forecast

Outputs → ./outputs/   ./models/   ./data/
"""

import os
import json
import time
import pickle
import warnings
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import yfinance as yf

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    HAS_VADER = True
except ImportError:
    HAS_VADER = False

from ta.momentum import RSIIndicator
from ta.trend import MACD
from ta.volatility import BollingerBands, AverageTrueRange

import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

try:
    from arch import arch_model as _arch_model
    HAS_ARCH = True
except ImportError:
    HAS_ARCH = False
    print("[WARN] `arch` not installed — falling back to rolling-std vol. "
          "Install with: pip install arch")


# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
@dataclass
class CFG:
    asset: str = "DOT-USD"
    years: int = 8
    horizon: int = 30

    # features / target
    vol_win: int = 20
    seq_len: int = 30
    fft_window: int = 64      # rolling FFT window (power of 2 preferred)

    # OOF CV
    n_splits: int = 5
    embargo: int = 5

    # GARCH
    use_garch: bool = True    # use GARCH(1,1) vol for target + feature

    # XGBoost
    xgb_num_rounds: int = 8000
    xgb_es_rounds: int = 400

    # MLP
    mlp_epochs: int = 200
    mlp_patience: int = 20

    # GRU
    gru_hidden: int = 128
    gru_epochs: int = 80
    gru_patience: int = 15

    # UNet
    unet_base_ch: int = 48
    unet_epochs: int = 80
    unet_patience: int = 15

    # Transformer
    tfm_d_model: int = 64
    tfm_nhead: int = 4
    tfm_layers: int = 2
    tfm_epochs: int = 80
    tfm_patience: int = 15

    # Toy trading eval
    cost_bps: int = 10

    # Sentiment (optional, slow)
    use_sentiment: bool = False
    sent_tickers: Tuple[str, ...] = ("BTC-USD", "SPY", "GLD")
    keywords: Tuple[str, ...] = (
        "inflation","cpi","ppi","jobs","payrolls","unemployment","recession","gdp",
        "fed","rates","hike","cut","fomc","qe","qt","yields",
        "election","congress","policy","tariff","sanctions","geopolitical","conflict"
    )

    # Macro
    macro_tickers: Optional[Dict[str, str]] = None

    def __post_init__(self):
        if self.macro_tickers is None:
            self.macro_tickers = {
                "GC=F": "gold",
                "SPY":  "spx",
                "TLT":  "bond",
                "^VIX": "vix",
            }


import argparse as _argparse
_ap = _argparse.ArgumentParser(description="Crypto/asset forecaster")
_ap.add_argument("--asset",   default="DOT-USD", help="yfinance ticker (e.g. BTC-USD, ETH-USD, AAPL, GC=F)")
_ap.add_argument("--years",   type=int, default=8,  help="Years of history to download")
_ap.add_argument("--horizon", type=int, default=30, help="Forecast horizon in days")
_args, _ = _ap.parse_known_args()

CFG = CFG(asset=_args.asset, years=_args.years, horizon=_args.horizon)

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR  = os.path.abspath(os.path.join(BASE_DIR, ".."))
DATA_DIR  = os.path.join(PROJ_DIR, "data")
_safe_asset = CFG.asset.replace("=", "").replace("^", "").replace("/", "-")
MODELS_DIR = os.path.join(PROJ_DIR, "models", _safe_asset)
OUT_DIR   = os.path.join(PROJ_DIR, "outputs", _safe_asset)
for _d in (DATA_DIR, MODELS_DIR, OUT_DIR):
    os.makedirs(_d, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Dynamic batch sizes — larger batches saturate GPU efficiently
BATCH_FLAT = 512 if DEVICE == "cuda" else 256
BATCH_SEQ  = 128 if DEVICE == "cuda" else 64

n_threads = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
torch.set_num_threads(n_threads)
print(f"Device={DEVICE}  threads={n_threads}  batch_flat={BATCH_FLAT}  batch_seq={BATCH_SEQ}")


# ─────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────
def embargo_splits(n: int, n_splits: int, embargo: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    idx = np.arange(n)
    splits = []
    for k in range(1, n_splits + 1):
        test_start = int(n * k / (n_splits + 1))
        test_end   = int(n * (k + 1) / (n_splits + 1))
        te = idx[test_start:test_end]
        tr_end = max(0, test_start - embargo)
        tr = idx[:tr_end]
        if len(tr) < 200 or len(te) < 40:
            continue
        splits.append((tr, te))
    return splits


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse yfinance MultiIndex columns to simple strings."""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = ["_".join([str(c) for c in col if c]).strip("_").lower()
                      for col in df.columns]
    else:
        df.columns = [str(c).lower() for c in df.columns]
    return df


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten MultiIndex columns and normalize OHLCV column names."""
    df = _flatten_columns(df)
    mapping = {}
    for want in ["open", "high", "low", "close", "adj close", "volume"]:
        for col in df.columns:
            if want in col:
                mapping[col] = want
                break
    df = df.rename(columns=mapping)
    keep = [c for c in ["open", "high", "low", "close", "adj close", "volume"]
            if c in df.columns]
    return df[keep].sort_index().dropna()


def dl_ohlcv(ticker: str, years: int) -> pd.DataFrame:
    safe = ticker.replace("=", "").replace("^", "")
    path = os.path.join(DATA_DIR, f"{safe}_{years}y.parquet")
    if os.path.exists(path):
        return _normalize_ohlcv(pd.read_parquet(path))

    df = yf.download(ticker, period=f"{years}y", interval="1d",
                     auto_adjust=False, progress=False, group_by="column")
    if df is None or df.empty:
        raise RuntimeError(f"No data for {ticker}")
    if hasattr(df.index, "tz") and df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    df = _normalize_ohlcv(df)
    df.to_parquet(path)
    return df


def dl_close(ticker: str, years: int) -> pd.Series:
    df = dl_ohlcv(ticker, years)
    col = "adj close" if "adj close" in df.columns else "close"
    s = df[col].squeeze()          # always a Series
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    s.name = ticker
    return s


def build_macro(years: int) -> pd.DataFrame:
    frames = []
    for raw, nice in CFG.macro_tickers.items():
        try:
            s = dl_close(raw, years)
        except Exception as e:
            print(f"[WARN] macro {raw} failed: {e}")
            continue
        df = s.to_frame() if isinstance(s, pd.Series) else s.copy()
        if df.shape[1] != 1:
            df = df.iloc[:, [0]]
        df.columns = [f"{nice}_close"]
        df[f"{nice}_ret"] = df[f"{nice}_close"].pct_change()
        z = ((df[f"{nice}_close"] - df[f"{nice}_close"].rolling(30).mean()) /
             (df[f"{nice}_close"].rolling(30).std() + 1e-9))
        df[f"{nice}_z30"] = z
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, axis=1).sort_index()


# ─────────────────────────────────────────────
# Sentiment (optional)
# ─────────────────────────────────────────────
def fetch_daily_sentiment(years: int) -> pd.DataFrame:
    if not HAS_VADER:
        return pd.DataFrame()
    _an = SentimentIntensityAnalyzer()
    end_dt   = pd.Timestamp.utcnow().tz_localize(None).normalize()
    start_dt = end_dt - pd.DateOffset(years=years)
    rows = []
    for tk in CFG.sent_tickers:
        try:
            news = yf.Ticker(tk).news or []
        except Exception:
            news = []
        for n in news:
            ts    = n.get("providerPublishTime")
            title = (n.get("title") or "").lower()
            if not ts or not title:
                continue
            dt = pd.to_datetime(ts, unit="s", utc=True).tz_convert(None).normalize()
            if not (start_dt <= dt <= end_dt):
                continue
            if any(k in title for k in CFG.keywords):
                sent = _an.polarity_scores(title)["compound"]
                rows.append({"date": dt, "ticker": tk, "sent": sent})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).set_index("date").sort_index()
    daily = df.groupby(["date", "ticker"])["sent"].mean().unstack("ticker")
    daily.columns = [f"sent_{c}" for c in daily.columns]
    daily["sent_overall"] = daily.mean(axis=1)
    for c in list(daily.columns):
        daily[f"{c}_ema3"] = daily[c].ewm(span=3, adjust=False).mean()
    return daily


# ─────────────────────────────────────────────
# GARCH conditional volatility
# ─────────────────────────────────────────────
def garch_conditional_vol(returns: pd.Series) -> pd.Series:
    """
    Fit GARCH(1,1) on the full returns series and return the
    in-sample conditional volatility (causal: σ_t depends only on ε_{t-1}).
    Falls back to rolling std if `arch` is not installed.
    """
    if not HAS_ARCH or not CFG.use_garch:
        return returns.rolling(CFG.vol_win).std().rename("garch_vol")

    r = returns.dropna() * 100          # scale for numerical stability
    try:
        am  = _arch_model(r, vol="Garch", p=1, q=1, dist="normal", rescale=False)
        res = am.fit(disp="off", show_warning=False)
        cv  = res.conditional_volatility / 100
        cv  = cv.reindex(returns.index)
        cv.name = "garch_vol"
        print(f"GARCH(1,1) fit  ω={res.params['omega']:.2e}  "
              f"α={res.params['alpha[1]']:.4f}  β={res.params['beta[1]']:.4f}")
        return cv
    except Exception as e:
        print(f"[WARN] GARCH fit failed ({e}), using rolling std")
        return returns.rolling(CFG.vol_win).std().rename("garch_vol")


# ─────────────────────────────────────────────
# FFT spectral features
# ─────────────────────────────────────────────
def rolling_fft_features(series: pd.Series, window: int = 64) -> pd.DataFrame:
    """
    Compute rolling FFT-based features over `window` past returns:
      fft_spec_entropy  — spectral entropy (low = predictable, concentrated power)
      fft_band_high     — fraction of power in 2–5 day cycles
      fft_band_mid      — fraction of power in 5–14 day cycles
      fft_band_low      — fraction of power in 14–30 day cycles
      fft_dom_period    — dominant cycle length (days)
    """
    vals = series.values.astype(np.float64)
    n    = len(vals)
    spec_entropy = np.full(n, np.nan)
    band_high    = np.full(n, np.nan)
    band_mid     = np.full(n, np.nan)
    band_low     = np.full(n, np.nan)
    dom_period   = np.full(n, np.nan)

    freqs = np.fft.rfftfreq(window)[1:]   # skip DC

    for i in range(window, n):
        seg  = vals[i - window:i]
        seg  = seg - seg.mean()
        pwr  = np.abs(np.fft.rfft(seg))[1:] ** 2
        total = pwr.sum() + 1e-10
        p     = pwr / total

        spec_entropy[i] = -np.sum(p * np.log(p + 1e-10))

        with np.errstate(divide="ignore", invalid="ignore"):
            periods = np.where(freqs > 0, 1.0 / freqs, np.inf)

        band_high[i]  = pwr[(periods >= 2)  & (periods < 5)].sum()  / total
        band_mid[i]   = pwr[(periods >= 5)  & (periods < 14)].sum() / total
        band_low[i]   = pwr[(periods >= 14) & (periods <= 30)].sum() / total
        dom_idx       = np.argmax(pwr)
        dom_period[i] = 1.0 / freqs[dom_idx] if freqs[dom_idx] > 0 else np.nan

    return pd.DataFrame({
        "fft_spec_entropy": spec_entropy,
        "fft_band_high":    band_high,
        "fft_band_mid":     band_mid,
        "fft_band_low":     band_low,
        "fft_dom_period":   dom_period,
    }, index=series.index)


# ─────────────────────────────────────────────
# Feature engineering
# ─────────────────────────────────────────────
def engineer_features(df_all: pd.DataFrame) -> pd.DataFrame:
    tmp = df_all.copy()

    tmp["close_log"] = np.log(tmp["close"])
    tmp["ret_1d"]    = tmp["close"].pct_change()
    tmp["ret_log"]   = tmp["close_log"].diff()

    # Rolling stats
    for w in [7, 14, 30]:
        tmp[f"roll_mean_{w}"] = tmp["close"].rolling(w).mean()
        tmp[f"roll_std_{w}"]  = tmp["close"].rolling(w).std()
        tmp[f"ret_std_{w}"]   = tmp["ret_1d"].rolling(w).std()

    # Standard technical indicators
    tmp["rsi14"] = RSIIndicator(close=tmp["close"], window=14).rsi()

    macd = MACD(close=tmp["close"], window_slow=26, window_fast=12, window_sign=9)
    tmp["macd"]        = macd.macd()
    tmp["macd_signal"] = macd.macd_signal()
    tmp["macd_diff"]   = macd.macd_diff()

    bb = BollingerBands(close=tmp["close"], window=20, window_dev=2)
    tmp["bb_high"] = bb.bollinger_hband()
    tmp["bb_low"]  = bb.bollinger_lband()
    den = (tmp["bb_high"] - tmp["bb_low"]).replace(0, np.nan)
    tmp["bb_pct"]  = ((tmp["close"] - tmp["bb_low"]) / den).clip(0, 1)

    # ATR — measures daily volatility range (requires high/low/close)
    if all(c in tmp.columns for c in ["high", "low", "close"]):
        atr = AverageTrueRange(high=tmp["high"], low=tmp["low"],
                               close=tmp["close"], window=14)
        tmp["atr14"] = atr.average_true_range()
        tmp["atr14_pct"] = tmp["atr14"] / tmp["close"]

    # OBV — momentum confirmation via volume
    if "volume" in tmp.columns:
        direction = np.sign(tmp["ret_1d"].fillna(0))
        tmp["obv"] = (direction * tmp["volume"]).cumsum()
        tmp["obv_ema10"] = tmp["obv"].ewm(span=10, adjust=False).mean()
        tmp["obv_signal"] = tmp["obv"] - tmp["obv_ema10"]

    # Lagged returns + prices
    for lag in [1, 2, 3, 5, 7, 14]:
        tmp[f"ret_lag_{lag}"]   = tmp["ret_1d"].shift(lag)
        tmp[f"close_lag_{lag}"] = tmp["close"].shift(lag)

    # Autocorrelation at key lags (frequency proxy)
    for lag in [5, 10, 21]:
        tmp[f"autocorr_{lag}"] = (
            tmp["ret_1d"].rolling(60).apply(
                lambda x: x.autocorr(lag=lag) if len(x) > lag else np.nan,
                raw=False
            )
        )

    # FFT spectral features
    fft_df = rolling_fft_features(tmp["ret_1d"].fillna(0), window=CFG.fft_window)
    for c in fft_df.columns:
        tmp[c] = fft_df[c].values

    # GARCH(1,1) conditional vol
    garch_vol = garch_conditional_vol(tmp["ret_1d"])
    tmp["garch_vol"] = garch_vol.values

    # Ratio of GARCH vol to rolling vol (vol regime signal)
    roll_vol = tmp["ret_1d"].rolling(CFG.vol_win).std()
    tmp["vol_20"]       = roll_vol
    tmp["garch_roll_ratio"] = (tmp["garch_vol"] / (roll_vol + 1e-9)).clip(0, 5)

    # Forward target — vol-adjusted using GARCH when available
    tmp["ret_1d_fwd1"] = tmp["ret_1d"].shift(-1)
    vol_for_target     = tmp["garch_vol"] if CFG.use_garch and HAS_ARCH else tmp["vol_20"]
    tmp["y_vadj"]      = tmp["ret_1d_fwd1"] / (vol_for_target + 1e-9)

    tmp.replace([np.inf, -np.inf], np.nan, inplace=True)
    tmp.dropna(inplace=True)
    return tmp


def feature_columns(df: pd.DataFrame) -> List[str]:
    exclude = {
        "open", "high", "low", "adj close", "volume",
        "close_log", "ret_1d", "ret_log", "ret_1d_fwd1",
        "vol_20", "y_vadj",
    }
    return [c for c in df.columns if c not in exclude]


# ─────────────────────────────────────────────
# XGBoost
# ─────────────────────────────────────────────
def xgb_params() -> Dict:
    return {
        "objective":       "reg:squarederror",
        "eta":             0.03,
        "max_depth":       6,
        "subsample":       0.85,
        "colsample_bytree":0.85,
        "lambda":          2.0,
        "eval_metric":     "mae",
        "seed":            42,
        "tree_method":     "hist",
        "device":          "cuda" if DEVICE == "cuda" else "cpu",
    }


def xgb_train_es(Xtr, ytr, Xva, yva) -> xgb.Booster:
    dtr = xgb.DMatrix(Xtr, label=ytr)
    dva = xgb.DMatrix(Xva, label=yva)
    return xgb.train(
        params=xgb_params(),
        dtrain=dtr,
        num_boost_round=CFG.xgb_num_rounds,
        evals=[(dtr, "train"), (dva, "eval")],
        early_stopping_rounds=CFG.xgb_es_rounds,
        verbose_eval=False,
    )


def xgb_predict(booster: xgb.Booster, X) -> np.ndarray:
    d = xgb.DMatrix(X)
    try:
        return booster.predict(d, iteration_range=(0, booster.best_iteration + 1))
    except Exception:
        return booster.predict(d)


# ─────────────────────────────────────────────
# Sequence helpers
# ─────────────────────────────────────────────
class SeqDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).view(-1, 1)
    def __len__(self):  return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]


def make_sequences(X2d, y1d, seq_len):
    Xs, ys = [], []
    for i in range(seq_len, len(X2d)):
        Xs.append(X2d[i - seq_len:i])
        ys.append(y1d[i])
    return np.array(Xs), np.array(ys)


# ─────────────────────────────────────────────
# Neural network models
# ─────────────────────────────────────────────
class ResMLPRegressor(nn.Module):
    """
    MLP with residual blocks + batch normalisation.
    Each block: Linear → BN → GELU → Dropout → Linear → BN → add skip.
    """
    def __init__(self, n_features: int, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.proj = nn.Linear(n_features, hidden)
        self.blocks = nn.ModuleList([
            self._res_block(hidden, dropout) for _ in range(3)
        ])
        self.head = nn.Linear(hidden, 1)

    @staticmethod
    def _res_block(h: int, drop: float) -> nn.Sequential:
        return nn.Sequential(
            nn.BatchNorm1d(h),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(h, h),
            nn.BatchNorm1d(h),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(h, h),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        for blk in self.blocks:
            x = x + blk(x)          # residual connection
        return self.head(x)


class GRURegressor(nn.Module):
    """Bidirectional GRU with LayerNorm on hidden state."""
    def __init__(self, n_features: int, hidden: int = None, layers: int = 2,
                 dropout: float = 0.15):
        super().__init__()
        hidden = hidden or CFG.gru_hidden
        self.gru = nn.GRU(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
            bidirectional=False,
        )
        self.ln   = nn.LayerNorm(hidden)
        self.head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(self.ln(out[:, -1, :]))


class UNet1DRegressor(nn.Module):
    """
    1-D UNet for sequence regression with dilated bottleneck.
    Input:  (B, T, C)  →  permute to (B, C, T) for Conv1d.
    Encoder: 2× [Conv-BN-ReLU × 2 → MaxPool2].
    Bottleneck: dilated conv (dilation=2) expands receptive field.
    Decoder: ConvTranspose1d + skip connections + crop alignment.
    Head: AdaptiveAvgPool1d(1) → Linear(base_ch, 1).
    """
    def __init__(self, n_features: int, base_ch: int = None, dropout: float = 0.15):
        super().__init__()
        ch = base_ch or CFG.unet_base_ch
        self.enc1       = self._block(n_features, ch)
        self.pool1      = nn.MaxPool1d(2)
        self.enc2       = self._block(ch,     ch * 2)
        self.pool2      = nn.MaxPool1d(2)
        self.bottleneck = self._dilated_block(ch * 2, ch * 4)
        self.up2        = nn.ConvTranspose1d(ch * 4, ch * 2, kernel_size=2, stride=2)
        self.dec2       = self._block(ch * 4, ch * 2)
        self.up1        = nn.ConvTranspose1d(ch * 2, ch,     kernel_size=2, stride=2)
        self.dec1       = self._block(ch * 2, ch)
        self.gap        = nn.AdaptiveAvgPool1d(1)
        self.dropout    = nn.Dropout(dropout)
        self.head       = nn.Linear(ch, 1)

    @staticmethod
    def _block(in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv1d(in_ch,  out_ch, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_ch), nn.ReLU(inplace=True),
            nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_ch), nn.ReLU(inplace=True),
        )

    @staticmethod
    def _dilated_block(in_ch: int, out_ch: int) -> nn.Sequential:
        """Bottleneck with dilation=2 to capture wider temporal context."""
        return nn.Sequential(
            nn.Conv1d(in_ch,  out_ch, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_ch), nn.ReLU(inplace=True),
            nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(out_ch), nn.ReLU(inplace=True),
        )

    @staticmethod
    def _crop(up: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        if up.shape[-1] > skip.shape[-1]:
            up = up[..., :skip.shape[-1]]
        return up

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x  = x.permute(0, 2, 1)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b  = self.bottleneck(self.pool2(e2))
        d2 = self.dec2(torch.cat([self._crop(self.up2(b), e2), e2], dim=1))
        d1 = self.dec1(torch.cat([self._crop(self.up1(d2), e1), e1], dim=1))
        return self.head(self.dropout(self.gap(d1).squeeze(-1)))


class TransformerRegressor(nn.Module):
    """
    Temporal Transformer encoder for sequence regression.
    - Learnable positional embeddings (better than sinusoidal for short seqs).
    - Pre-LayerNorm encoder layers (more stable training).
    - Global average pool over time → Linear regression head.
    Input: (B, T, C)
    """
    def __init__(self, n_features: int, seq_len: int = None,
                 d_model: int = None, nhead: int = None,
                 num_layers: int = None, dropout: float = 0.1):
        super().__init__()
        d   = d_model    or CFG.tfm_d_model
        nh  = nhead      or CFG.tfm_nhead
        nl  = num_layers or CFG.tfm_layers
        sl  = seq_len    or CFG.seq_len

        self.input_proj = nn.Linear(n_features, d)
        self.pos_emb    = nn.Parameter(torch.zeros(1, sl, d))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=nh, dim_feedforward=d * 4,
            dropout=dropout, batch_first=True, norm_first=True,   # Pre-LN
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=nl)
        self.gap  = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T  = x.size(1)
        x  = self.input_proj(x) + self.pos_emb[:, :T, :]
        x  = self.transformer(x)
        x  = self.gap(x.permute(0, 2, 1)).squeeze(-1)
        return self.head(x)


# ─────────────────────────────────────────────
# Training loop (AMP + scheduler)
# ─────────────────────────────────────────────
def train_es_torch(model, tr_loader, va_loader,
                   lr: float = 1e-3, epochs: int = 200, patience: int = 15):
    model = model.to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    # Cosine annealing with warm restarts — helps escape local minima
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        opt, T_0=20, T_mult=2, eta_min=lr * 1e-3
    )
    loss_fn = nn.HuberLoss(delta=0.5)       # robust to outlier returns

    # Mixed-precision scaler (no-op on CPU)
    use_amp = (DEVICE == "cuda")
    amp_ctx  = torch.cuda.amp.autocast if use_amp else (lambda: __import__("contextlib").nullcontext())
    scaler_amp = torch.cuda.amp.GradScaler(enabled=use_amp)

    best       = float("inf")
    best_state = None
    bad        = 0

    for epoch in range(epochs):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            with amp_ctx():
                pred = model(xb)
                loss = loss_fn(pred, yb)
            scaler_amp.scale(loss).backward()
            scaler_amp.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler_amp.step(opt)
            scaler_amp.update()
        sched.step()

        model.eval()
        vals = []
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                with amp_ctx():
                    vals.append(loss_fn(model(xb), yb).item())
        v = float(np.mean(vals))

        if v < best - 1e-6:
            best       = v
            best_state = {k: t.detach().cpu().clone()
                          for k, t in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best


def predict_torch(model, X) -> np.ndarray:
    model.eval()
    X_t = torch.tensor(X, dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        return model(X_t).detach().cpu().numpy().reshape(-1)


# ─────────────────────────────────────────────
# Recursive forecast
# ─────────────────────────────────────────────
def stacked_recursive_forecast(
    df_prices: pd.DataFrame,
    feat_cols: List[str],
    meta: Ridge,
    final_xgb: xgb.Booster,
    scaler: StandardScaler,
    final_mlp: nn.Module,
    final_gru: nn.Module,
    final_unet: nn.Module,
    final_tfm: nn.Module,
    resid_q10: float,
    resid_q90: float,
) -> pd.DataFrame:
    hist = df_prices.copy()
    rows = []

    for _ in range(CFG.horizon):
        feats_h = engineer_features(hist)
        if len(feats_h) < max(CFG.seq_len + 10, 80):
            raise RuntimeError("Not enough history for forecasting window.")

        X_last   = feats_h[feat_cols].iloc[-1:].values
        xgb_p    = float(xgb_predict(final_xgb, X_last)[0])

        X_last_s = scaler.transform(X_last).astype(np.float32)
        mlp_p    = float(predict_torch(final_mlp, X_last_s)[0])

        X_all_s  = scaler.transform(feats_h[feat_cols].values).astype(np.float32)
        x_seq    = X_all_s[-CFG.seq_len:]
        gru_p    = float(predict_torch(final_gru,  x_seq[None, :, :])[0])
        unet_p   = float(predict_torch(final_unet, x_seq[None, :, :])[0])
        tfm_p    = float(predict_torch(final_tfm,  x_seq[None, :, :])[0])

        yhat = float(meta.predict(
            np.array([[xgb_p, gru_p, mlp_p, unet_p, tfm_p]], dtype=np.float32)
        )[0])
        ylo = yhat + resid_q10
        yhi = yhat + resid_q90

        vol_last      = float(feats_h["garch_vol"].iloc[-1]
                              if "garch_vol" in feats_h.columns
                              else feats_h["vol_20"].iloc[-1])
        pred_ret      = yhat * vol_last
        pred_ret_lo   = ylo  * vol_last
        pred_ret_hi   = yhi  * vol_last

        prev_close  = float(hist["close"].iloc[-1])
        next_close  = prev_close * (1.0 + pred_ret)
        next_date   = hist.index[-1] + pd.Timedelta(days=1)

        new_row = hist.iloc[[-1]].copy()
        new_row.index = [next_date]
        new_row["close"] = next_close
        for col in ["open", "high", "low", "volume", "adj close"]:
            if col in new_row.columns:
                new_row[col] = next_close

        hist = pd.concat([hist, new_row]).sort_index().ffill()
        rows.append({
            "date":             next_date,
            "pred_close":       next_close,
            "pred_ret":         pred_ret,
            "pred_close_low":   prev_close * (1.0 + pred_ret_lo),
            "pred_close_high":  prev_close * (1.0 + pred_ret_hi),
        })

    return pd.DataFrame(rows).set_index("date")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def main():
    t0 = time.time()
    print(f"ASSET={CFG.asset}  years={CFG.years}  horizon={CFG.horizon}  device={DEVICE}")

    # 1) Download base asset
    df = dl_ohlcv(CFG.asset, CFG.years)

    # 2) Join macro + (optional) sentiment
    df_all = df.copy()
    macro  = build_macro(CFG.years)
    if not macro.empty:
        # Reset MultiIndex if yfinance produced one, then join
        if isinstance(df_all.index, pd.MultiIndex):
            df_all = df_all.reset_index(level=list(range(1, df_all.index.nlevels)))
        if isinstance(macro.index, pd.MultiIndex):
            macro = macro.reset_index(level=list(range(1, macro.index.nlevels)))
        df_all = df_all.join(macro, how="left").ffill()

    if CFG.use_sentiment:
        sent = fetch_daily_sentiment(CFG.years)
        if not sent.empty:
            df_all = df_all.join(sent, how="left").ffill()

    hist_path = os.path.join(DATA_DIR, "history_prices_plus_macro.parquet")
    df_all.to_parquet(hist_path)
    print(f"Saved history: {hist_path}  rows={len(df_all)}")

    # 3) Features + target
    feats     = engineer_features(df_all)
    feat_cols = feature_columns(feats)
    X_df      = feats[feat_cols]
    y         = feats["y_vadj"].values.astype(np.float32)
    dates     = feats.index
    print(f"Features: {len(feat_cols)}   Samples: {len(y)}")

    # 4) OOF training with embargo
    splits = embargo_splits(len(X_df), CFG.n_splits, CFG.embargo)
    if len(splits) < 2:
        raise RuntimeError("Not enough splits. Increase years or lower splits/embargo.")

    oof         = pd.DataFrame(index=dates)
    oof["y"]    = y
    oof["xgb"]  = np.nan
    oof["mlp"]  = np.nan
    oof["gru"]  = np.nan
    oof["unet"] = np.nan
    oof["tfm"]  = np.nan

    for k, (tr_idx, te_idx) in enumerate(splits, 1):
        X_tr = X_df.iloc[tr_idx].values;  y_tr = y[tr_idx]
        X_te = X_df.iloc[te_idx].values;  y_te = y[te_idx]

        # ── XGBoost ──
        cut = int(len(X_tr) * 0.9)
        bx  = xgb_train_es(X_tr[:cut], y_tr[:cut], X_tr[cut:], y_tr[cut:])
        oof.iloc[te_idx, oof.columns.get_loc("xgb")] = xgb_predict(bx, X_te)

        # ── Scale for NNs ──
        sc     = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr).astype(np.float32)
        X_te_s = sc.transform(X_te).astype(np.float32)

        # ── ResMLP ──
        cut2    = int(len(X_tr_s) * 0.9)
        tr_ds   = torch.utils.data.TensorDataset(
            torch.tensor(X_tr_s[:cut2]), torch.tensor(y_tr[:cut2]).view(-1, 1))
        va_ds   = torch.utils.data.TensorDataset(
            torch.tensor(X_tr_s[cut2:]), torch.tensor(y_tr[cut2:]).view(-1, 1))
        tr_loader = DataLoader(tr_ds, batch_size=BATCH_FLAT, shuffle=True,  num_workers=0)
        va_loader = DataLoader(va_ds, batch_size=BATCH_FLAT, shuffle=False, num_workers=0)

        mlp = ResMLPRegressor(n_features=X_tr_s.shape[1])
        mlp, _ = train_es_torch(mlp, tr_loader, va_loader,
                                epochs=CFG.mlp_epochs, patience=CFG.mlp_patience)
        oof.iloc[te_idx, oof.columns.get_loc("mlp")] = predict_torch(mlp, X_te_s)

        # ── Sequence models (GRU / UNet / Transformer) ──
        Xtr_seq, ytr_seq = make_sequences(X_tr_s, y_tr, CFG.seq_len)
        Xte_seq, yte_seq = make_sequences(X_te_s, y_te, CFG.seq_len)

        if len(Xtr_seq) > 200 and len(Xte_seq) > 20:
            cut3 = int(len(Xtr_seq) * 0.9)
            tr_seq_loader = DataLoader(
                SeqDataset(Xtr_seq[:cut3], ytr_seq[:cut3]),
                batch_size=BATCH_SEQ, shuffle=True,  num_workers=0)
            va_seq_loader = DataLoader(
                SeqDataset(Xtr_seq[cut3:], ytr_seq[cut3:]),
                batch_size=BATCH_SEQ, shuffle=False, num_workers=0)

            n_f = Xtr_seq.shape[-1]

            gru = GRURegressor(n_features=n_f)
            gru, _ = train_es_torch(gru, tr_seq_loader, va_seq_loader,
                                    epochs=CFG.gru_epochs, patience=CFG.gru_patience)

            unet = UNet1DRegressor(n_features=n_f)
            unet, _ = train_es_torch(unet, tr_seq_loader, va_seq_loader,
                                     epochs=CFG.unet_epochs, patience=CFG.unet_patience)

            tfm = TransformerRegressor(n_features=n_f, seq_len=CFG.seq_len)
            tfm, _ = train_es_torch(tfm, tr_seq_loader, va_seq_loader,
                                    epochs=CFG.tfm_epochs, patience=CFG.tfm_patience)

            te_dates = dates[te_idx][CFG.seq_len:]
            oof.loc[te_dates, "gru"]  = predict_torch(gru,  Xte_seq)
            oof.loc[te_dates, "unet"] = predict_torch(unet, Xte_seq)
            oof.loc[te_dates, "tfm"]  = predict_torch(tfm,  Xte_seq)

        print(f"Fold {k}/{len(splits)} done — train={len(tr_idx)}  test={len(te_idx)}")

    # 5) Stacking meta-model
    oof_aligned = oof.dropna(subset=["xgb", "mlp", "gru", "unet", "tfm", "y"]).copy()
    if len(oof_aligned) < 200:
        raise RuntimeError(
            "Too few aligned OOF rows. Reduce seq_len or n_splits.")

    Z  = oof_aligned[["xgb", "gru", "mlp", "unet", "tfm"]].values
    yy = oof_aligned["y"].values
    meta = Ridge(alpha=1.0).fit(Z, yy)
    oof_aligned["stack"] = meta.predict(Z)

    mae  = mean_absolute_error(yy, oof_aligned["stack"])
    r2   = r2_score(yy, oof_aligned["stack"])
    hit  = float(np.mean(np.sign(yy) == np.sign(oof_aligned["stack"].values)))
    ic   = float(np.corrcoef(yy, oof_aligned["stack"].values)[0, 1])
    print(f"\nSTACK OOF → MAE={mae:.6f}  R²={r2:.4f}  Hit={hit:.3f}  IC={ic:.3f}")

    # 6) Toy backtest with transaction costs
    theta    = np.percentile(np.abs(oof_aligned["stack"].values), 60)
    vol_aln  = feats.loc[oof_aligned.index, "garch_vol" if "garch_vol" in feats.columns else "vol_20"].values
    true_ret = feats.loc[oof_aligned.index, "ret_1d_fwd1"].values
    pos      = np.where(oof_aligned["stack"].values >  theta,  1,
               np.where(oof_aligned["stack"].values < -theta, -1, 0))
    cost     = (CFG.cost_bps / 1e4) * (pos != 0).astype(float)
    strat    = pos * true_ret - cost
    sharpe   = float(np.sqrt(365) * strat.mean() / (strat.std() + 1e-9))
    print(f"Toy Sharpe (cost={CFG.cost_bps} bps, θ={theta:.4f}): {sharpe:.3f}")

    # 7) Calibrated residual quantiles
    resid     = yy - oof_aligned["stack"].values
    q10, q90  = np.quantile(resid, [0.10, 0.90])
    print(f"Residual quantiles: q10={float(q10):.6f}  q90={float(q90):.6f}")

    oof_path = os.path.join(OUT_DIR, "oof_predictions_stacked.csv")
    oof_aligned.to_csv(oof_path)
    print("Saved:", oof_path)

    # 8) Final refit on 3-year rolling window
    cutoff     = df_all.index.max() - pd.DateOffset(years=3)
    df_roll    = df_all.loc[df_all.index >= cutoff].copy()
    feats_roll = engineer_features(df_roll)
    Xr_df      = feats_roll[feat_cols]
    yr         = feats_roll["y_vadj"].values.astype(np.float32)
    Xr         = Xr_df.values

    # XGBoost final
    cutf       = int(len(Xr) * 0.9)
    final_xgb  = xgb_train_es(Xr[:cutf], yr[:cutf], Xr[cutf:], yr[cutf:])

    # Scaler + ResMLP final
    scaler = StandardScaler()
    Xr_s   = scaler.fit_transform(Xr).astype(np.float32)
    cut_m  = int(len(Xr_s) * 0.9)
    tr_ds  = torch.utils.data.TensorDataset(
        torch.tensor(Xr_s[:cut_m]), torch.tensor(yr[:cut_m]).view(-1, 1))
    va_ds  = torch.utils.data.TensorDataset(
        torch.tensor(Xr_s[cut_m:]), torch.tensor(yr[cut_m:]).view(-1, 1))
    tr_loader = DataLoader(tr_ds, batch_size=BATCH_FLAT, shuffle=True,  num_workers=0)
    va_loader = DataLoader(va_ds, batch_size=BATCH_FLAT, shuffle=False, num_workers=0)
    final_mlp = ResMLPRegressor(n_features=Xr_s.shape[1])
    final_mlp, _ = train_es_torch(final_mlp, tr_loader, va_loader,
                                  epochs=300, patience=20)

    # Sequence models final (GRU + UNet + Transformer share same loaders)
    Xseq, yseq = make_sequences(Xr_s, yr, CFG.seq_len)
    cut_g      = int(len(Xseq) * 0.9)
    tr_loader  = DataLoader(SeqDataset(Xseq[:cut_g], yseq[:cut_g]),
                            batch_size=BATCH_SEQ, shuffle=True,  num_workers=0)
    va_loader  = DataLoader(SeqDataset(Xseq[cut_g:], yseq[cut_g:]),
                            batch_size=BATCH_SEQ, shuffle=False, num_workers=0)

    n_f = Xseq.shape[-1]
    final_gru  = GRURegressor(n_features=n_f)
    final_gru, _ = train_es_torch(final_gru, tr_loader, va_loader,
                                  epochs=CFG.gru_epochs, patience=CFG.gru_patience)

    final_unet = UNet1DRegressor(n_features=n_f)
    final_unet, _ = train_es_torch(final_unet, tr_loader, va_loader,
                                   epochs=CFG.unet_epochs, patience=CFG.unet_patience)

    final_tfm  = TransformerRegressor(n_features=n_f, seq_len=CFG.seq_len)
    final_tfm, _ = train_es_torch(final_tfm, tr_loader, va_loader,
                                  epochs=CFG.tfm_epochs, patience=CFG.tfm_patience)

    # 9) Recursive forecast
    fcst = stacked_recursive_forecast(
        df_prices   = df_all,
        feat_cols   = feat_cols,
        meta        = meta,
        final_xgb   = final_xgb,
        scaler      = scaler,
        final_mlp   = final_mlp,
        final_gru   = final_gru,
        final_unet  = final_unet,
        final_tfm   = final_tfm,
        resid_q10   = float(q10),
        resid_q90   = float(q90),
    )
    fcst_path = os.path.join(OUT_DIR, "forecast_next_30d_stacked.csv")
    fcst.to_csv(fcst_path)
    print("Saved:", fcst_path)
    print(fcst.to_string())

    # 10) Save all artifacts
    final_xgb.save_model(os.path.join(MODELS_DIR, "xgb_final.json"))
    torch.save(final_mlp.state_dict(),  os.path.join(MODELS_DIR, "mlp_final.pt"))
    torch.save(final_gru.state_dict(),  os.path.join(MODELS_DIR, "gru_final.pt"))
    torch.save(final_unet.state_dict(), os.path.join(MODELS_DIR, "unet_final.pt"))
    torch.save(final_tfm.state_dict(),  os.path.join(MODELS_DIR, "tfm_final.pt"))

    with open(os.path.join(MODELS_DIR, "scaler.pkl"),    "wb") as f: pickle.dump(scaler, f)
    with open(os.path.join(MODELS_DIR, "meta_ridge.pkl"),"wb") as f: pickle.dump(meta,   f)
    with open(os.path.join(MODELS_DIR, "feature_cols.json"), "w") as f:
        json.dump(feat_cols, f, indent=2)
    cfg_dict = {k: (list(v) if isinstance(v, tuple) else v)
                for k, v in CFG.__dict__.items()}
    with open(os.path.join(OUT_DIR, "run_config.json"), "w") as f:
        json.dump(cfg_dict, f, indent=2)

    print(f"\nModels saved to: {MODELS_DIR}")
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
