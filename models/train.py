"""
train.py
--------
Training loop for the two-tower recommender.

Features
--------
  - Binary cross-entropy loss (positive / negative interactions)
  - AdamW optimizer with weight decay
  - CosineAnnealingLR scheduler
  - Per-epoch validation AUC with early stopping
  - Checkpoint saving (best val AUC)
  - Full ranking evaluation (NDCG@K, P@K, R@K) after training
  - CPU + GPU (CUDA / MPS) support

Usage
-----
    # from project root
    python -m models.train

    # override hyper-params
    python -m models.train --epochs 20 --lr 3e-4 --batch-size 2048 --output-dim 128
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# project imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from data.preprocess import build_dataset
from data.dataset import make_loaders
from models.two_tower import TwoTowerModel, build_model
from models.evaluate import compute_auc, ranking_metrics

CHECKPOINT_DIR = Path(__file__).parent / "checkpoints"


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def bce_loss(preds: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy with label smoothing to reduce overconfidence."""
    smooth = 0.05
    labels_smooth = labels * (1 - smooth) + 0.5 * smooth
    return nn.functional.binary_cross_entropy(preds, labels_smooth)


# ---------------------------------------------------------------------------
# Catalog and positive mask builders
# ---------------------------------------------------------------------------

def build_catalog(
    dataset_dict: dict,
    device: torch.device,
    item_idx_map: torch.Tensor | None = None,
    genre: torch.Tensor | None = None,
    year: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (item_idx, genre_vec, year_norm) tensors covering the full catalog.

    Optional tensors allow reusing cached tensors instead of rebuilding them
    every epoch.
    """
    if item_idx_map is not None and genre is not None and year is not None:
        return item_idx_map, genre, year

    movies = dataset_dict["movies"].sort_values("item_idx")
    item_idx = torch.tensor(movies["item_idx"].values, dtype=torch.long, device=device)
    genre = torch.tensor(np.stack(movies["genre_vec"].values), dtype=torch.float32, device=device)
    year = torch.tensor(movies["year_norm"].values, dtype=torch.float32, device=device)
    return item_idx, genre, year


def build_positive_mask(dataset_dict: dict, device: torch.device) -> torch.Tensor:
    """Boolean (n_users × n_items) mask of training positives per user."""
    train = dataset_dict["train"]
    pos = train[train["label"] >= 0.5]
    mask = torch.zeros(
        dataset_dict["n_users"], dataset_dict["n_items"],
        dtype=torch.bool, device=device,
    )
    user_idx = torch.tensor(pos["user_idx"].values, dtype=torch.long, device=device)
    item_idx = torch.tensor(pos["item_idx"].values, dtype=torch.long, device=device)
    mask[user_idx, item_idx] = True
    return mask


# ---------------------------------------------------------------------------
# Softmax Loss
# ---------------------------------------------------------------------------

def sampled_softmax_loss(
    model: TwoTowerModel,
    pos_batch: dict[str, torch.Tensor],
    item_idx: torch.Tensor,
    genre: torch.Tensor,
    year: torch.Tensor,
    pos_mask: torch.Tensor,
) -> torch.Tensor:
    """Cross-entropy over the full item catalog for positive interactions.

    Other positives already seen by the same user in the training set are
    masked out so they are not treated as negatives.
    """
    user_vec = model.user_tower(
        pos_batch["user_idx"],
        pos_batch["occ_idx"],
        pos_batch["age_norm"],
        pos_batch["gender_m"],
    )
    item_vec = model.item_tower(item_idx, genre, year)

    logits = (user_vec @ item_vec.T) / model.temperature
    logits = logits + model.item_bias[item_idx].unsqueeze(0)
    logits = logits + model.user_bias[pos_batch["user_idx"]].unsqueeze(1)
    logits = logits + model.global_bias

    targets = pos_batch["item_idx"]
    user_ids = pos_batch["user_idx"]
    mask = pos_mask[user_ids].clone()
    mask[torch.arange(len(user_ids), device=logits.device), targets] = False
    logits = logits.masked_fill(mask, -1e9)
    return F.cross_entropy(logits, targets)


# ---------------------------------------------------------------------------
# One training epoch
# ---------------------------------------------------------------------------

def train_epoch(
    model: TwoTowerModel,
    loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float = 1.0,
    loss_fn: str = "sampled_softmax",
    catalog: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    pos_mask: torch.Tensor | None = None,
) -> float:
    model.train()
    total_loss = 0.0
    total_n = 0

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        optimizer.zero_grad()

        if loss_fn == "sampled_softmax":
            mask = batch["label"] >= 0.5
            if mask.sum() < 1:
                continue

            pos_batch = {k: v[mask] for k, v in batch.items()}

            if catalog is None or pos_mask is None:
                raise ValueError("sampled_softmax requires catalog and pos_mask")

            item_idx, genre, year = catalog
            loss = sampled_softmax_loss(
                model, pos_batch, item_idx, genre, year, pos_mask
            )
            n = len(pos_batch["label"])
        elif loss_fn == "bce":
            preds = model(batch)
            loss = bce_loss(preds, batch["label"])
            n = len(batch["label"])
        else:
            raise ValueError(f"Unknown loss_fn: {loss_fn}")

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item() * n
        total_n += n

    return total_loss / max(total_n, 1)


# ---------------------------------------------------------------------------
# Main trainer
# ---------------------------------------------------------------------------

def train(
    epochs:      int   = 15,
    lr:          float = 1e-3,
    weight_decay:float = 1e-4,
    batch_size:  int   = 1024,
    output_dim:  int   = 64,
    dropout:     float = 0.2,
    patience:    int   = 4,
    k_values:    list  = [5, 10, 20],
    device_name: str   = "auto",
    save_dir:    Path  = CHECKPOINT_DIR,
    loss_fn:     str   = "sampled_softmax",
) -> dict:
    """
    Full training run. Returns a results dict with final metrics.
    """
    # ── Device ────────────────────────────────────────────────────────────
    if device_name == "auto":
        device = (
            torch.device("cuda") if torch.cuda.is_available()
            else torch.device("mps")  if torch.backends.mps.is_available()
            else torch.device("cpu")
        )
    else:
        device = torch.device(device_name)
    print(f"Device: {device}")

    # ── Data ──────────────────────────────────────────────────────────────
    print("\nBuilding dataset …")
    ds = build_dataset()
    train_loader, val_loader, test_loader = make_loaders(ds, batch_size=batch_size)

    # ── Model ─────────────────────────────────────────────────────────────
    model = build_model(ds, output_dim=output_dim, dropout=dropout).to(device)
    print(f"Loss: {loss_fn}")
    counts = model.param_count()
    print(f"\nModel: {counts['total']:,} parameters  "
          f"(user tower {counts['user_tower']:,}  |  item tower {counts['item_tower']:,})")

    catalog = build_catalog(ds, device) if loss_fn == "sampled_softmax" else None
    pos_mask = build_positive_mask(ds, device) if loss_fn == "sampled_softmax" else None

    # ── Optimizer + Scheduler ─────────────────────────────────────────────
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.01)

    # ── Training loop ─────────────────────────────────────────────────────
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_path = save_dir / "best_model.pt"

    best_epoch = 0
    best_metric = -float("inf")
    best_val_auc = 0.0
    patience_counter = 0
    history: list[dict] = []

    if loss_fn == "sampled_softmax":
        print(f"\n{'Epoch':>6}  {'Train Loss':>11}  {'Val AUC':>9}  {'Val NDCG@10':>11}  {'Time':>7}  {'LR':>10}")
        print("─" * 70)
    else:
        print(f"\n{'Epoch':>6}  {'Train Loss':>11}  {'Val AUC':>9}  {'Time':>7}  {'LR':>10}")
        print("─" * 56)

    training_start = time.time()

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            loss_fn=loss_fn,
            catalog=catalog,
            pos_mask=pos_mask,
        )
        val_auc = compute_auc(model, val_loader, device)
        if loss_fn == "sampled_softmax":
            val_ranking = ranking_metrics(
                model=model,
                test_interactions=ds["val"],
                train_interactions=ds["train"],
                item_features=ds["movies"],
                user_features=ds["users"],
                device=device,
                k_values=[10],
                max_users=None,
                random_state=42,
            )
            val_ndcg10 = float(
                val_ranking.get("warm/NDCG@10", val_ranking.get("NDCG@10", 0.0))
            )
            selection_metric = val_ndcg10
        else:
            val_ndcg10 = None
            selection_metric = val_auc
        scheduler.step()

        elapsed = time.time() - t0
        lr_now  = scheduler.get_last_lr()[0]

        marker = "  ◀ best" if selection_metric > best_metric else ""
        if loss_fn == "sampled_softmax":
            print(
                f"{epoch:>6}  {train_loss:>11.5f}  {val_auc:>9.4f}  "
                f"{val_ndcg10:>11.4f}  {elapsed:>6.1f}s  {lr_now:>10.2e}{marker}"
            )
        else:
            print(f"{epoch:>6}  {train_loss:>11.5f}  {val_auc:>9.4f}  {elapsed:>6.1f}s  {lr_now:>10.2e}{marker}")

        entry = {"epoch": epoch, "train_loss": train_loss, "val_auc": val_auc}
        if val_ndcg10 is not None:
            entry["val_ndcg@10"] = val_ndcg10
        history.append(entry)

        # ── Checkpoint best model ─────────────────────────────────────────
        if selection_metric > best_metric:
            best_metric = selection_metric
            best_val_auc = val_auc
            best_epoch = epoch
            patience_counter = 0
            torch.save(
                {
                    "epoch":        epoch,
                    "model_state":  model.state_dict(),
                    "cfg":          model.cfg,
                    "val_auc":      val_auc,
                    "val_ndcg@10":  val_ndcg10,
                    "user2idx":     ds["user2idx"],
                    "item2idx":     ds["item2idx"],
                    "idx2item":     ds["idx2item"],
                },
                best_path,
            )
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch} (no improvement for {patience} epochs).")
                break

    total_training_time = time.time() - training_start

    print(f"\nBest val AUC: {best_val_auc:.4f}  (saved to {best_path})")

    # ── Load best weights for ranking eval ────────────────────────────────
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    print("\nRunning ranking evaluation on test set …")
    ranking = ranking_metrics(
        model=model,
        test_interactions=ds["test"],
        train_interactions=ds["train"],
        item_features=ds["movies"],
        user_features=ds["users"],
        device=device,
        k_values=k_values,
        max_users=None,
        random_state=42,
        exclude_interactions=ds["val"],
    )

    test_auc = compute_auc(model, test_loader, device)

    # ── Print evaluation report ─────────────────────────────────────────
    print_evaluation_report(
        test_auc=test_auc,
        ranking=ranking,
        best_epoch=ckpt["epoch"],
        k_values=k_values,
        elapsed_time=total_training_time,
    )

    # Save results JSON alongside checkpoint
    results = {
        "best_epoch": ckpt["epoch"],
        "best_val_auc": best_val_auc,
        "test_auc": test_auc,
        "evaluation_config": {
            "k_values": k_values,
            "max_users": None,
            "random_state": 42,
        },
        "loss_fn": loss_fn,
        **ranking,
        "history": history,
    }

    results_path = save_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    return results

# ---------------------------------------------------------------------------
# Evaluation report
# ---------------------------------------------------------------------------

def print_evaluation_report(
    test_auc: float,
    ranking: dict[str, float | int],
    best_epoch: int,
    k_values: list[int] = [5, 10, 20],
    elapsed_time: float | None = None,
) -> None:
    """Print a structured summary of model evaluation."""

    width = 68

    def section(title: str):
        print(f"\n{'=' * width}")
        print(f"  {title}")
        print(f"{'=' * width}")

    # ── Model summary ─────────────────────────────────────────────
    section("MODEL EVALUATION SUMMARY")

    print(f"  Best epoch       : {best_epoch}")
    print(f"  Test AUC         : {test_auc:.4f}")

    if elapsed_time is not None:
        print(f"  Training time    : {elapsed_time:.1f}s")

    # ── Evaluation coverage ───────────────────────────────────────
    section("EVALUATION COVERAGE")

    eligible = ranking.get("n_users_eligible", 0)
    evaluated = ranking.get("n_users_evaluated", 0)

    print(f"  Eligible users   : {eligible:,}")
    print(f"  Evaluated users  : {evaluated:,}")

    if eligible:
        coverage = evaluated / eligible * 100
        print(f"  Coverage         : {coverage:.1f}%")

    # ── Headline personalisation metric (warm users) ──────────────
    section("HEADLINE PERSONALISATION METRIC (WARM USERS)")

    warm_n = ranking.get("warm/n_users", 0)
    cold_n = ranking.get("cold/n_users", 0)
    warm_ndcg = ranking.get("warm/NDCG@10")
    cold_ndcg = ranking.get("cold/NDCG@10")

    warm_str = f"{warm_ndcg:.4f}" if warm_ndcg is not None else "N/A"
    cold_str = f"{cold_ndcg:.4f}" if cold_ndcg is not None else "N/A"
    print(f"  Warm users (train history) : {warm_n:,}  NDCG@10 = {warm_str}")
    print(f"  Cold users (no history)    : {cold_n:,}  NDCG@10 = {cold_str}")
    print("  Note: cold users have untrained embeddings; their scores reflect item priors.")

    # ── Overall ranking metrics ───────────────────────────────────
    section("OVERALL RANKING METRICS (ALL EVALUATED USERS)")

    print(f"  {'Metric':<12}", end="")
    for k in k_values:
        print(f"{'@' + str(k):>12}", end="")
    print()

    print(f"  {'-' * 48}")

    for metric in ["P", "R", "NDCG"]:
        print(f"  {metric:<12}", end="")

        for k in k_values:
            value = ranking.get(f"{metric}@{k}")
            formatted = f"{value:.4f}" if value is not None else "N/A"
            print(f"{formatted:>12}", end="")

        print()

    # ── Cohort analysis ───────────────────────────────────────────
    for cohort_type, title in [
        ("activity", "USER ACTIVITY COHORTS"),
        ("gender", "GENDER COHORTS"),
    ]:
        section(title)

        cohort_names = (
            ["no_history", "low", "medium", "high"]
            if cohort_type == "activity"
            else ["male", "female"]
        )

        print(
            f"  {'Cohort':<12}"
            f"{'Users':>9}"
            f"{'P@10':>12}"
            f"{'R@10':>12}"
            f"{'NDCG@10':>12}"
        )
        print(f"  {'-' * 57}")

        found = False

        for cohort in cohort_names:
            prefix = f"{cohort_type}/{cohort}"

            n = ranking.get(f"{prefix}/n_users")

            if n is None:
                continue

            found = True

            values = [
                ranking.get(f"{prefix}/{metric}@10")
                for metric in ["P", "R", "NDCG"]
            ]

            formatted = [
                f"{v:.4f}" if v is not None else "N/A"
                for v in values
            ]

            print(
                f"  {cohort:<12}"
                f"{n:>9,}"
                f"{formatted[0]:>12}"
                f"{formatted[1]:>12}"
                f"{formatted[2]:>12}"
            )

        if not found:
            print("  No cohort metrics available.")

    print(f"\n{'=' * width}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train two-tower recommender")
    parser.add_argument("--epochs",      type=int,   default=15)
    parser.add_argument("--lr",          type=float, default=1e-3)
    parser.add_argument("--batch-size",  type=int,   default=1024)
    parser.add_argument("--output-dim",  type=int,   default=64)
    parser.add_argument("--dropout",     type=float, default=0.2)
    parser.add_argument("--patience",    type=int,   default=4)
    parser.add_argument("--device",      type=str,   default="auto")
    parser.add_argument("--loss",        type=str,   default="sampled_softmax", choices=["bce", "sampled_softmax"])
    args = parser.parse_args()

    train(
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        output_dim=args.output_dim,
        dropout=args.dropout,
        patience=args.patience,
        device_name=args.device,
        loss_fn=args.loss,
    )