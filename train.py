"""
train.py — MedAttnAID Training Script
Sprint 3 · Algorithm 3

Training procedure:
  - AdamW optimiser  (lr=1e-3, weight_decay=1e-4)
  - ReduceLROnPlateau scheduler  (patience=5, factor=0.5)
  - Early stopping               (patience=50)
  - Xavier/Glorot initialisation
  - CPLoss with training-set normalisation statistics

Usage
-----
  python train.py --data_dir ./data --output_dir ./outputs

Expected data layout
--------------------
  data/
    train/   *.npy  — each file: array (N_windows, L, f)
    val/     *.npy
"""

import argparse
import os
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from model import TAAE
from loss  import CPLoss


# ── Helpers ───────────────────────────────────────────────────────────────────

def xavier_init(model: nn.Module):
    """Apply Xavier/Glorot initialisation to all Linear and LSTM weights."""
    for name, param in model.named_parameters():
        if "weight_ih" in name or "weight" in name and param.dim() == 2:
            nn.init.xavier_uniform_(param)
        elif "weight_hh" in name:
            nn.init.orthogonal_(param)
        elif "bias" in name:
            nn.init.zeros_(param)


def load_npy_split(directory: str, window_len: int, input_dim: int) -> TensorDataset:
    """Load all .npy files in a directory into a single TensorDataset."""
    arrays = []
    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(f"Directory does not exist: {directory}")
    
    npy_files = sorted(directory.glob("*.npy"))
    if not npy_files:
        raise FileNotFoundError(f"No .npy files found in {directory}")
    
    for fp in npy_files:
        arr = np.load(fp).astype(np.float32)
        # accept shapes: (N, L, f) or (N, L) → unsqueeze
        if arr.ndim == 2:
            arr = arr[:, :, np.newaxis]
        # trim to window_len if necessary
        arr = arr[:, :window_len, :input_dim]
        arrays.append(arr)
    
    data = np.concatenate(arrays, axis=0)
    tensor_data = torch.from_numpy(data)
    return TensorDataset(tensor_data)


def save_checkpoint(model, path: str):
    torch.save(model.state_dict(), path)


def load_checkpoint(model, path: str):
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model


# ── Main training procedure ───────────────────────────────────────────────────

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] Device : {device}")

    # ── Data ─────────────────────────────────────────────────────────────────
    print("[train] Loading data ...")
    train_ds = load_npy_split(args.train_dir, args.window_len, args.input_dim)
    val_ds   = load_npy_split(args.val_dir,   args.window_len, args.input_dim)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )
    print(f"[train] Train windows: {len(train_ds):,}  |  Val windows: {len(val_ds):,}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = TAAE(
        input_dim=args.input_dim,
        window_len=args.window_len,
        d_latent=args.d_latent,
        d_attn=args.d_attn,
    ).to(device)
    xavier_init(model)
    print(f"[train] TAAE parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ── Loss + normalisation stats ────────────────────────────────────────────
    loss_fn = CPLoss(
        lambda_fidelity=args.lambda_fidelity,
        lambda_pattern=args.lambda_pattern,
        lambda_trend=args.lambda_trend,
    )
    # NOTE: CPLoss min-max normalisation stats are sensitive.
    # Computing them from an untrained model can bias the scaled loss terms.
    # We therefore postpone this step until after a short warm-up.
    print("[train] CPLoss normalisation stats will be computed after warm-up ...")
    loss_fn = loss_fn.to(device)


    # ── Optimiser & scheduler ─────────────────────────────────────────────────
    optimiser = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode="min", factor=0.5, patience=5
    )

    # ── Output directory ──────────────────────────────────────────────────────
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = str(out_dir / "best_model.pt")

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val_loss    = float("inf")
    patience_counter = 0
    history          = {"train_loss": [], "val_loss": [], "lr": []}
    early_stop_epoch = None

    print(f"\n[train] Starting training (max {args.max_epochs} epochs) ...\n")

    norm_stats_computed = False

    warmup_epochs_for_norm = getattr(args, "warmup_epochs_for_norm", 5)

    for epoch in range(1, args.max_epochs + 1):
        t0 = time.time()

        # ── Train phase ───────────────────────────────────────────────────────

        model.train()
        total_train = 0.0
        n_batches   = 0

        for (batch,) in train_loader:
            batch = batch.to(device)

            optimiser.zero_grad()
            x_hat, alpha = model(batch)
            loss = loss_fn(batch, x_hat)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimiser.step()

            total_train += loss.item()
            n_batches   += 1

        avg_train = total_train / n_batches

        # ── Val phase ─────────────────────────────────────────────────────────
        model.eval()
        total_val = 0.0
        n_val     = 0

        with torch.no_grad():
            for (batch,) in val_loader:
                batch = batch.to(device)
                x_hat, _ = model(batch)
                loss = loss_fn(batch, x_hat)
                total_val += loss.item()
                n_val     += 1

        avg_val = total_val / n_val

        # ── LR scheduler (ReduceLROnPlateau) ──────────────────────────────────
        scheduler.step(avg_val)
        current_lr = optimiser.param_groups[0]["lr"]

        # ── Early stopping ────────────────────────────────────────────────────
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            patience_counter = 0
            save_checkpoint(model, ckpt_path)
        else:
            patience_counter += 1

        # ── Compute CPLoss normalisation stats after warm-up ──────────────
        if (not norm_stats_computed) and (epoch >= warmup_epochs_for_norm):
            print(f"[train] Computing CPLoss normalisation stats at epoch {epoch} ...")
            loss_fn.compute_norm_stats(train_loader, model, device=device)
            loss_fn = loss_fn.to(device)
            norm_stats_computed = True

        # ── Logging ───────────────────────────────────────────────────────────
        history["train_loss"].append(avg_train)

        history["val_loss"].append(avg_val)
        history["lr"].append(current_lr)

        if epoch % 10 == 0 or epoch == 1:
            elapsed = time.time() - t0
            print(
                f"Epoch {epoch:4d}/{args.max_epochs} | "
                f"Train: {avg_train:.6f} | "
                f"Val: {avg_val:.6f} | "
                f"LR: {current_lr:.2e} | "
                f"Patience: {patience_counter}/{args.patience} | "
                f"Time: {elapsed:.1f}s"
            )

        if patience_counter >= args.patience:
            early_stop_epoch = epoch
            print(f"\n[train] Early stopping at epoch {epoch}.")
            break

    if early_stop_epoch is None:
        early_stop_epoch = args.max_epochs

    # ── Save training history ─────────────────────────────────────────────────
    history["early_stop_epoch"] = early_stop_epoch
    history["best_val_loss"]    = best_val_loss
    history_path = out_dir / "training_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    # Save final norm stats
    stats = {
        "pattern_min": loss_fn.pattern_min,   "pattern_max": loss_fn.pattern_max,
        "trend_min":   loss_fn.trend_min,     "trend_max":   loss_fn.trend_max,
        "fidelity_min":loss_fn.fidelity_min,  "fidelity_max":loss_fn.fidelity_max,
    }
    with open(out_dir / "cploss_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\n[train] Done. Best val loss: {best_val_loss:.6f}")
    print(f"[train] Best model saved  → {ckpt_path}")
    print(f"[train] History saved     → {history_path}")

    return model, history


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="MedAttnAID — Training Script")

    # Paths
    p.add_argument("--train_dir",   default="data/train",   help="Directory of training .npy files")
    p.add_argument("--val_dir",     default="data/val",     help="Directory of validation .npy files")
    p.add_argument("--output_dir",  default="outputs",      help="Where to save model and logs")

    # Model
    p.add_argument("--input_dim",   type=int,   default=2,    help="ECG channels (default 2)")
    p.add_argument("--window_len",  type=int,   default=100,  help="Window length L (default 100)")
    p.add_argument("--d_latent",    type=int,   default=16,   help="Latent dimension")
    p.add_argument("--d_attn",      type=int,   default=32,   help="Attention dimension")

    # Training
    p.add_argument("--max_epochs",    type=int,   default=1000)
    p.add_argument("--batch_size",    type=int,   default=80)
    p.add_argument("--learning_rate", type=float, default=1e-3)
    p.add_argument("--weight_decay",  type=float, default=1e-4)
    p.add_argument("--patience",      type=int,   default=50)
    p.add_argument("--num_workers",   type=int,   default=0)

    # CPLoss normalisation warm-up
    p.add_argument("--warmup_epochs_for_norm", type=int, default=5, help="Epochs before computing CPLoss normalisation stats")

    # Loss weights
    p.add_argument("--lambda_fidelity", type=float, default=0.3)
    p.add_argument("--lambda_pattern",  type=float, default=0.3)
    p.add_argument("--lambda_trend",    type=float, default=0.4)

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
