# Alpha Engine

A multi-asset financial forecasting system using a strictly-causal deep learning architecture with integrated risk management. Predicts price movements across crypto, equities, commodities, forex, and prediction markets across multiple time horizons.

## Features

- **Causal 1D U-Net** — zero future-leakage architecture guaranteeing no lookahead bias
- **Multi-asset coverage** — crypto, equities (SPY, etc.), commodities (gold, oil), forex, prediction markets
- **Multiple time horizons** — 10-minute, 1-hour, and daily forecasts
- **Self-supervised regime detection** — classifies market into trending, ranging, high-volatility, and mean-reverting regimes
- **Sharpe-optimized training** — loss function directly optimizes risk-adjusted returns
- **Integrated risk management** — Kelly criterion sizing, correlation filters, drawdown circuit breakers
- **Ranked predictions** — assets ranked by expected Sharpe contribution for portfolio construction
- **HPC support** — SLURM job scripts for cluster training

## Architecture

```
Multi-Asset Pipeline
├── Data Layer        yfinance OHLCV + 20+ technical features
├── Model             Causal 1D U-Net with RegimeBottleneck
├── Outputs           Position, expected return, volatility forecast
└── Risk Layer        Kelly sizing → correlation filter → circuit breaker
```

### Model (`src/multi_asset/model.py`)
Strictly-causal 1D U-Net built from `CausalConv1d` primitives. Encoder/decoder blocks for hierarchical feature learning with a `RegimeBottleneck` that classifies current market regime. `MultiOutputHead` produces position signal, expected return, and volatility estimate.

### Features (`src/multi_asset/data.py`)
Log returns, OBI proxy (order book imbalance), Garman-Klass volatility, z-scores, volume ratios, cyclical time encodings, RSI, MACD, Bollinger Bands, ATR, and AR(1)-based regime labels.

### Risk Management (`src/multi_asset/risk.py`)
- Kelly criterion with 25% overbetting cap
- Max 10% position per asset
- 8% rolling drawdown circuit breaker (5-day window)
- Correlation filter: limits simultaneous exposure to 3+ correlated assets
- Regime scaling: 50% position reduction in high-volatility regimes

## Usage

### Train
```bash
python src/train_multi_asset.py --tickers BTC-USD ETH-USD SPY GLD --horizon 1h --epochs 50
```

### Predict
```bash
python src/train_multi_asset.py --tickers BTC-USD ETH-USD SPY GLD --horizon 1h --predict-only
```

### SLURM (HPC)
```bash
sbatch slurm/train_multi_asset.slurm
```

## Requirements

```
torch
pandas
numpy
yfinance
scikit-learn
ta-lib
arch
xgboost
```

## Project Structure

```
alpha-engine/
├── src/
│   ├── multi_asset/
│   │   ├── model.py          # Causal U-Net architecture
│   │   ├── data.py           # Data pipeline & feature engineering
│   │   ├── train.py          # Sharpe-optimized training loop
│   │   ├── predict.py        # Inference & ranked predictions
│   │   └── risk.py           # Risk management framework
│   ├── train_multi_asset.py  # CLI entry point
│   ├── train_pipeline.py     # Legacy single-asset pipeline
│   └── smoke_test.py         # Environment verification
├── slurm/                    # HPC job scripts
├── configs/                  # Configuration files
├── data/                     # Cached market data (gitignored)
├── models/                   # Trained checkpoints (gitignored)
└── outputs/                  # Predictions & results (gitignored)
```
