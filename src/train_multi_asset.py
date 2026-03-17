"""
train_multi_asset.py — CLI entry point for the Multi-Asset Causal U-Net
=======================================================================
Training:
    python src/train_multi_asset.py --tickers BTC-USD ETH-USD GC=F SPY AAPL \\
        --horizon 1day --epochs 100

Inference (ranked predictions):
    python src/train_multi_asset.py --predict \\
        --tickers BTC-USD ETH-USD GC=F SPY AAPL EURUSD=X \\
        --horizon 1day --top_n 5

Horizons:  10min (uses 15m bars), 1hr, 1day

Default tickers cover all asset classes:
    crypto, equities, gold/silver/copper/oil, forex, (Polymarket via POLY_ prefix)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader, random_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
sys.path.insert(0, BASE_DIR)

DEFAULT_TICKERS = [
    # Crypto
    "BTC-USD", "ETH-USD", "SOL-USD",
    # Equities
    "SPY", "QQQ", "AAPL", "NVDA",
    # Metals & commodities
    "GC=F",   # Gold futures
    "SI=F",   # Silver futures
    "HG=F",   # Copper futures
    "CL=F",   # Crude oil
    # Forex
    "EURUSD=X", "GBPUSD=X",
]


# ── Training ──────────────────────────────────────────────────────────────────

def run_train(args: argparse.Namespace) -> None:
    from multi_asset.data import MultiAssetDataset
    from multi_asset.model import CausalUNet
    from multi_asset.train import train_one_epoch, evaluate

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | Tickers: {len(args.tickers)} | Horizon: {args.horizon}")

    data_dir  = os.path.join(PROJ_DIR, "data")
    models_dir = os.path.join(PROJ_DIR, "models", "multi_asset")
    os.makedirs(models_dir, exist_ok=True)

    ds = MultiAssetDataset(
        tickers  = args.tickers,
        horizon  = args.horizon,
        seq_len  = args.seq_len,
        data_dir = data_dir,
        stride   = args.stride,
    )

    n_train = int(0.85 * len(ds))
    n_val   = len(ds) - n_train
    train_ds, val_ds = random_split(
        ds, [n_train, n_val], generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=min(4, os.cpu_count() or 1), pin_memory=device == "cuda")
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=min(2, os.cpu_count() or 1))

    n_features = ds[0][0].shape[0]
    print(f"Input features: {n_features}")

    model = CausalUNet(
        n_features=n_features,
        base_ch=args.base_ch,
        n_levels=args.n_levels,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)

    best_sharpe  = -999.0
    ckpt_path    = os.path.join(models_dir, "best_model.pt")
    patience_cnt = 0

    for epoch in range(1, args.epochs + 1):
        tr  = train_one_epoch(model, train_loader, optimizer, device)
        val = evaluate(model, val_loader, device)
        scheduler.step()

        print(f"Epoch {epoch:3d}/{args.epochs}  "
              f"loss={tr['loss']:.4f}  "
              f"train_sharpe={tr['sharpe']:.3f}  "
              f"val_sharpe={val['sharpe']:.3f}  "
              f"val_sortino={val['sortino']:.3f}")

        if val["sharpe"] > best_sharpe:
            best_sharpe  = val["sharpe"]
            patience_cnt = 0
            torch.save(model.state_dict(), ckpt_path)
            print(f"  → saved best (val_sharpe={best_sharpe:.3f})")
        else:
            patience_cnt += 1
            if patience_cnt >= args.patience:
                print(f"Early stopping at epoch {epoch} (patience={args.patience})")
                break

    cfg = {
        "n_features": n_features,
        "base_ch":    args.base_ch,
        "n_levels":   args.n_levels,
        "seq_len":    args.seq_len,
        "horizon":    args.horizon,
        "tickers":    args.tickers,
    }
    with open(os.path.join(models_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    print(f"\nDone. Best val Sharpe: {best_sharpe:.3f}")
    print(f"Model: {ckpt_path}")


# ── Inference ─────────────────────────────────────────────────────────────────

def run_predict(args: argparse.Namespace) -> None:
    from multi_asset.predict import MultiAssetPredictor
    from multi_asset.risk import RiskManager

    models_dir = os.path.join(PROJ_DIR, "models", "multi_asset")
    cfg_path   = os.path.join(models_dir, "config.json")
    model_path = os.path.join(models_dir, "best_model.pt")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"No model at {model_path} — run training first.")

    with open(cfg_path) as f:
        cfg = json.load(f)

    device   = "cuda" if torch.cuda.is_available() else "cpu"
    horizon  = args.horizon or cfg.get("horizon", "1day")
    tickers  = args.tickers or cfg.get("tickers", DEFAULT_TICKERS)
    seq_len  = cfg.get("seq_len", 128)

    predictor = MultiAssetPredictor(
        model_path   = model_path,
        n_features   = cfg["n_features"],
        device       = device,
        risk_manager = RiskManager(),
    )

    print(f"Predicting {len(tickers)} assets | horizon={horizon}")
    results = predictor.rank_assets(
        tickers  = tickers,
        horizon  = horizon,
        seq_len  = seq_len,
        data_dir = os.path.join(PROJ_DIR, "data"),
        top_n    = args.top_n,
    )
    predictor.print_ranked(results)

    if args.json_out:
        out = [r.to_dict() for r in results]
        with open(args.json_out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"JSON saved → {args.json_out}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-Asset Causal U-Net — train or predict",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--predict", action="store_true",
                        help="Run inference instead of training")
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS,
                        help="yfinance tickers (e.g. BTC-USD GC=F EURUSD=X)")
    parser.add_argument("--horizon", default="1day",
                        choices=["10min", "1hr", "1day"])

    # Training hyperparameters
    parser.add_argument("--epochs",     type=int,   default=100)
    parser.add_argument("--batch_size", type=int,   default=64)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--seq_len",    type=int,   default=128)
    parser.add_argument("--base_ch",    type=int,   default=64)
    parser.add_argument("--n_levels",   type=int,   default=3)
    parser.add_argument("--stride",     type=int,   default=4,
                        help="Window stride for dataset generation")
    parser.add_argument("--patience",   type=int,   default=15,
                        help="Early stopping patience (epochs)")

    # Inference options
    parser.add_argument("--top_n",    type=int, default=5)
    parser.add_argument("--json_out", type=str, default=None,
                        help="Write ranked predictions to this JSON file")

    args = parser.parse_args()

    if args.predict:
        run_predict(args)
    else:
        run_train(args)


if __name__ == "__main__":
    main()
