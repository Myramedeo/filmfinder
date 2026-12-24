"""
evaluate.py
-----------
Offline ranking metrics for the two-tower recommender.

Metrics implemented
-------------------
  - AUC-ROC          (interaction-level, fast proxy during training)
  - Precision@K      (user-level, averaged)
  - Recall@K         (user-level, averaged)
  - NDCG@K           (user-level, averaged) 

Evaluation protocol
-------------------
For each user in the evaluation set:
  1. Collect all items the user interacted with positively (label = 1).
  2. Score every item the user has NOT seen in training using the model.
  3. Rank all candidate items by predicted score descending.
  4. Compute precision / recall / NDCG within the top-K.

This mirrors the real evaluation used in industry (leave-one-out or
leave-last-N-out).  In practice we use the full test set so the metric
is stable.
"""

from __future__ import annotations

import math
from collections import defaultdict

import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score


# ---------------------------------------------------------------------------
# Interaction-level metrics  (fast, used every epoch)
# ---------------------------------------------------------------------------

def binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Calculate binary ROC-AUC using scikit-learn."""

    labels = np.asarray(labels).ravel()
    scores = np.asarray(scores).ravel()

    # AUC is undefined when only one class is present
    if np.unique(labels).size < 2:
        return float("nan")

    return float(roc_auc_score(labels, scores))


# ---------------------------------------------------------------------------
# Ranking metrics helpers
# ---------------------------------------------------------------------------

def _dcg(relevances: list[int], k: int) -> float:
    """Discounted Cumulative Gain at K."""
    return sum(
        rel / math.log2(rank + 2)
        for rank, rel in enumerate(relevances[:k])
    )


def _ndcg_at_k(relevances: list[int], k: int) -> float:
    """Normalised DCG at K."""
    ideal = sorted(relevances, reverse=True)
    idcg  = _dcg(ideal, k)
    if idcg == 0:
        return 0.0
    return _dcg(relevances, k) / idcg


def _precision_at_k(relevances: list[int], k: int) -> float:
    return sum(relevances[:k]) / k


def _recall_at_k(relevances: list[int], k: int, n_pos: int) -> float:
    if n_pos == 0:
        return 0.0
    return sum(relevances[:k]) / n_pos


# ---------------------------------------------------------------------------
# Per-user ranking evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def ranking_metrics(
    model: torch.nn.Module,
    test_interactions: "pd.DataFrame",
    train_interactions: "pd.DataFrame",
    item_features: "pd.DataFrame",
    user_features: "pd.DataFrame",
    device: torch.device,
    k_values: list[int] = [5, 10, 20],
    max_users: int | None = None,
    random_state: int = 42,
    exclude_interactions: "pd.DataFrame | None" = None,
) -> dict[str, float | int]:
    """
    Compute user-level Precision@K, Recall@K, NDCG@K.

    For each test user:
      - Positive items  = items rated ≥ threshold in test set
      - Candidate items = all items NOT seen in training (and, at test time,
                          not seen in validation either, since that is known history)
      - Score each candidate with the model, rank, evaluate top-K

    Args:
        model:               trained TwoTowerModel
        test_interactions:   DataFrame with columns [user_idx, item_idx, label]
        train_interactions:  DataFrame with columns [user_idx, item_idx, label]
        item_features:       movies DataFrame from build_dataset()
        device:              torch device
        k_values:            list of K values to report
        max_users:           evaluate at most this many users (for speed)
        exclude_interactions: optional additional history frame (e.g. validation set)
                              whose items are removed from candidates
    """
    # Check user features contain required columns
    required_user_cols = {
        "user_idx",
        "age_norm",
        "gender_m",
        "occ_idx",
    }

    missing_cols = required_user_cols - set(user_features.columns)

    if missing_cols:
        raise ValueError(
            f"Missing required user feature columns: {missing_cols}"
        )

    if user_features["user_idx"].duplicated().any():
        raise ValueError("Duplicate user_idx values in user_features.")
    
    model.eval()

    # Build per-user look-ups
    train_seen: dict[int, set[int]] = defaultdict(set)
    for row in train_interactions.itertuples():
        train_seen[row.user_idx].add(row.item_idx)

    extra_seen: dict[int, set[int]] = defaultdict(set)
    if exclude_interactions is not None:
        for row in exclude_interactions.itertuples():
            extra_seen[row.user_idx].add(row.item_idx)

    test_pos: dict[int, set[int]] = defaultdict(set)
    for row in test_interactions.itertuples():
        if row.label == 1.0:
            test_pos[row.user_idx].add(row.item_idx)

    # Pre-compute ALL item embeddings once (cheap: ~1682 items)
    all_item_idx   = torch.tensor(item_features["item_idx"].values,  dtype=torch.long).to(device)
    all_genre_vec  = torch.tensor(
        np.stack(item_features["genre_vec"].values), dtype=torch.float32
    ).to(device)
    all_year_norm  = torch.tensor(item_features["year_norm"].values, dtype=torch.float32).to(device)

    item_vecs = model.item_tower(all_item_idx, all_genre_vec, all_year_norm)  # (n_items, D)
    item_idx_list = item_features["item_idx"].values                          # np array

    # Determine if the model has learned biases (item, user, global)
    has_bias = hasattr(model, "item_bias") and hasattr(model, "user_bias") and hasattr(model, "global_bias")
    item_bias = model.item_bias[all_item_idx] if has_bias else None
    global_bias = model.global_bias if has_bias else None
    temperature = model.temperature if hasattr(model, "temperature") else 1.0

    # Collect user features for test users
    test_users = np.array(list(test_pos.keys()), dtype=np.int64)

    if max_users is not None and len(test_users) > max_users:
        rng = np.random.default_rng(random_state)
        test_users = rng.choice(
            test_users,
            size=max_users,
            replace=False,
        )

    test_users = test_users.tolist()
    n_evaluated = len(test_users)

    # Count training interactions per user
    user_activity = train_interactions.groupby("user_idx").size()

    # Build user feature lookup
    user_feat_df = user_features.set_index("user_idx")

    # Eligible users must have positive test interactions
    eligible_users = np.array(
        [
            u for u in test_pos
            if len(test_pos[u]) > 0 and u in user_feat_df.index
        ],
        dtype=np.int64,
    )

    n_eligible = len(eligible_users)

    # Create activity cohorts using the full eligible population
    activity_counts = pd.Series(
        {
            u: int(user_activity.get(u, 0))
            for u in eligible_users
        }
    )

    # Users with zero training interactions (unseen/untrained user embeddings) are
    # reported separately; low/medium/high are terciles of the remaining users.
    activity_cohorts = pd.Series("no_history", index=activity_counts.index, dtype=object)
    active_mask = activity_counts > 0
    activity_ranks = activity_counts[active_mask].rank(
        method="average",
        pct=True,
    )

    activity_cohorts[active_mask] = pd.cut(
        activity_ranks,
        bins=[0, 1/3, 2/3, 1],
        labels=["low", "medium", "high"],
        include_lowest=True,
    )

    # Random sampling, if requested
    test_users = eligible_users.copy()

    if max_users is not None and len(test_users) > max_users:
        rng = np.random.default_rng(random_state)

        test_users = rng.choice(
            test_users,
            size=max_users,
            replace=False,
        )

    # Store individual user metrics
    per_user_results = {}

    # Look up demographic features from the users DataFrame
    user_feat_df = user_features.set_index("user_idx")

    for user_idx in test_users:
        if user_idx not in test_pos or len(test_pos[user_idx]) == 0:
            continue

        # Skip users not in the user features DataFrame (shouldn't happen)
        if user_idx not in user_feat_df.index:
            continue

        # Build user batch (single user, repeated for vectorised tower call)
        row = user_feat_df.loc[user_idx]

        user_batch = {
            "user_idx": torch.tensor(
                [user_idx], dtype=torch.long
            ).to(device),

            "occ_idx": torch.tensor(
                [int(row["occ_idx"])], dtype=torch.long
            ).to(device),

            "age_norm": torch.tensor(
                [float(row["age_norm"])], dtype=torch.float32
            ).to(device),

            "gender_m": torch.tensor(
                [float(row["gender_m"])], dtype=torch.float32
            ).to(device),
        }
        
        user_vec = model.user_tower(
            user_batch["user_idx"],
            user_batch["occ_idx"],
            user_batch["age_norm"],
            user_batch["gender_m"],
        )  # (1, D)

        # Cosine similarity against all items, plus learned biases when present
        scores = (user_vec @ item_vecs.T).squeeze(0)          # (n_items,)
        if has_bias:
            scores = (
                scores / temperature
                + item_bias
                + model.user_bias[user_batch["user_idx"]].squeeze(0)
                + global_bias.squeeze(0)
            )
        scores_np = scores.cpu().numpy()

        # Filter out training (and optional validation) items
        seen = train_seen.get(user_idx, set()) | extra_seen.get(user_idx, set())
        mask = np.array([idx not in seen for idx in item_idx_list], dtype=bool)
        candidate_items = item_idx_list[mask]
        candidate_scores = scores_np[mask]

        # Sort by score descending
        order = np.argsort(-candidate_scores)
        ranked_items = candidate_items[order]

        # Ground truth
        pos_items = test_pos[user_idx]
        relevances = [1 if item in pos_items else 0 for item in ranked_items]
        n_pos = len(pos_items)

        user_metrics = {}

        for k in k_values:
            user_metrics[f"P@{k}"] = _precision_at_k(relevances, k)
            user_metrics[f"R@{k}"] = _recall_at_k(relevances, k, n_pos)
            user_metrics[f"NDCG@{k}"] = _ndcg_at_k(relevances, k)

        per_user_results[user_idx] = user_metrics

    # Aggregate results across users and cohorts
    results = {}

    evaluated_users = list(per_user_results.keys())
    n_evaluated = len(evaluated_users)

    results["n_users_eligible"] = n_eligible
    results["n_users_evaluated"] = n_evaluated

    if n_evaluated == 0:
        return results

    # Overall metrics
    for metric in per_user_results[evaluated_users[0]]:
        results[metric] = float(
            np.mean([
                per_user_results[u][metric]
                for u in evaluated_users
            ])
        )

    # Activity cohort metrics
    for cohort in ["no_history", "low", "medium", "high"]:

        cohort_users = [
            u for u in evaluated_users
            if activity_cohorts.loc[u] == cohort
        ]

        if not cohort_users:
            continue

        prefix = f"activity/{cohort}"

        results[f"{prefix}/n_users"] = len(cohort_users)

        for metric in per_user_results[cohort_users[0]]:
            results[f"{prefix}/{metric}"] = float(
                np.mean([
                    per_user_results[u][metric]
                    for u in cohort_users
                ])
            )

    # Warm (has training history) vs cold (no training history) segments.
    # Warm users are the headline personalisation population: cold users have
    # untrained user embeddings, so their scores are dominated by item priors.
    for segment, is_warm in [("warm", True), ("cold", False)]:
        segment_users = [
            u for u in evaluated_users
            if (activity_cohorts.loc[u] != "no_history") == is_warm
        ]

        if not segment_users:
            continue

        prefix = f"{segment}"
        results[f"{prefix}/n_users"] = len(segment_users)

        for metric in per_user_results[segment_users[0]]:
            results[f"{prefix}/{metric}"] = float(
                np.mean([
                    per_user_results[u][metric]
                    for u in segment_users
                ])
            )

    # Explicit headline personalisation metric (warm users only)
    results["headline_metric"] = "warm/NDCG@10"
    if "warm/NDCG@10" in results:
        results["headline_NDCG@10"] = results["warm/NDCG@10"]

    # Gender cohort metrics
    for gender, label in [(1.0, "male"), (0.0, "female")]:

        cohort_users = [
            u for u in evaluated_users
            if float(user_feat_df.loc[u, "gender_m"]) == gender
        ]

        if not cohort_users:
            continue

        prefix = f"gender/{label}"

        results[f"{prefix}/n_users"] = len(cohort_users)

        for metric in per_user_results[cohort_users[0]]:
            results[f"{prefix}/{metric}"] = float(
                np.mean([
                    per_user_results[u][metric]
                    for u in cohort_users
                ])
            )

    return results


# ---------------------------------------------------------------------------
# Batch-level AUC helper (called every epoch from trainer)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_auc(model: torch.nn.Module, loader: DataLoader, device: torch.device,) -> float:
    """Compute binary AUC over a DataLoader of interactions."""

    model.eval()
    all_labels, all_scores = [], []

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        preds = model(batch)

        all_labels.append(batch["label"].cpu().numpy())
        all_scores.append(preds.cpu().numpy())

    if not all_labels or not all_scores:
        return float("nan")

    labels = np.concatenate(all_labels).ravel()
    scores = np.concatenate(all_scores).ravel()
    
    return binary_auc(labels, scores)