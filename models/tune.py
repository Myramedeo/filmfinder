"""
tune.py
-------
Optuna hyper-parameter search for the two-tower recommender, optimising
warm-user NDCG@10 on the validation split.

Protocol
--------
  * Objective  : validation ``warm/NDCG@10`` (the repo's headline metric).
  * Search     : Optuna TPE sampler + MedianPruner over training epochs.
  * Hold-out   : the test split is never touched during the search. The
                 final retrain / test evaluation only happens once, for the
                 best trial (or when you run ``models.train`` yourself).

Usage
-----
    # from project root
    python -m models.tune --n-trials 60

    # quick smoke test
    python -m models.tune --n-trials 3 --max-epochs 5 --max-users 100

    # re-train the best config found in an earlier study and report test metrics
    python -m models.tune --retrain-best
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import optuna

from data.preprocess import build_dataset
from models.train import train

STUDY_DIR = Path(__file__).parent / "checkpoints"
STUDY_NAME = "filmfinder-warm-ndcg10"


# ---------------------------------------------------------------------------
# Search space
# ---------------------------------------------------------------------------

def suggest_params(trial: optuna.Trial, max_epochs: int) -> dict:
    """Sample one training config for a trial."""
    min_epochs = min(5, max_epochs)
    params = {
        "lr": trial.suggest_float("lr", 1e-4, 5e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
        "output_dim": trial.suggest_categorical("output_dim", [32, 64, 128]),
        "tower_hidden": trial.suggest_categorical("tower_hidden", [64, 128, 256]),
        "batch_size": trial.suggest_categorical("batch_size", [512, 1024, 2048]),
        "epochs": trial.suggest_int("epochs", min_epochs, max_epochs),
        "patience": trial.suggest_int("patience", 2, 6),
    }
    return params


def make_objective(
    dataset: dict,
    device_name: str = "auto",
    max_epochs: int = 20,
    max_users: int | None = None,
    seeds: tuple[int, ...] = (42,),
):
    """Build the Optuna objective closure.

    ``dataset`` is built once and reused across trials to avoid re-parsing
    MovieLens on every evaluation. With multiple ``seeds`` each trial is run
    once per seed and the mean validation warm/NDCG@10 is reported, which
    dampens the noise from the small warm-user cohort.
    """

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, max_epochs)
        seed_scores: list[float] = []

        for seed_i, seed in enumerate(seeds):
            def epoch_callback(epoch: int, entry: dict, seed_i: int = seed_i) -> bool:
                value = float(entry.get("val_ndcg@10", 0.0))
                # Unique step per (seed, epoch) so Optuna stores every value.
                trial.report(value, seed_i * max_epochs + epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()
                return False

            # Each run gets its own scratch dir so checkpoints/results never
            # clobber the real models/checkpoints artefacts.
            with tempfile.TemporaryDirectory(prefix=f"optuna_trial_{trial.number}_") as tmp:
                results = train(
                    epochs=params["epochs"],
                    lr=params["lr"],
                    weight_decay=params["weight_decay"],
                    batch_size=params["batch_size"],
                    output_dim=params["output_dim"],
                    dropout=params["dropout"],
                    tower_hidden=params["tower_hidden"],
                    patience=params["patience"],
                    device_name=device_name,
                    save_dir=Path(tmp),
                    loss_fn="sampled_softmax",
                    seed=seed,
                    save_checkpoint=False,
                    evaluate_test=False,
                    dataset=dataset,
                    val_max_users=max_users,
                    epoch_callback=epoch_callback,
                    verbose=False,
                )

            best = results.get("best_val_ndcg@10")
            seed_scores.append(float(best) if best is not None else 0.0)

        return float(sum(seed_scores) / len(seed_scores))

    return objective


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def build_study(storage: str | None, study_name: str) -> optuna.Study:
    return optuna.create_study(
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=15),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5,
            n_warmup_steps=2,
            interval_steps=1,
        ),
    )


def print_best(study: optuna.Study) -> None:
    print(f"\nBest trial: #{study.best_trial.number}")
    print(f"  warm/NDCG@10 (val): {study.best_value:.4f}")
    print("  params:")
    for key, value in study.best_params.items():
        print(f"    {key:<14} = {value}")


def retrain_best(study: optuna.Study, dataset: dict, device_name: str, save_dir: Path) -> dict:
    """Retrain the best trial's config once and run the full test evaluation."""
    params = dict(study.best_params)
    print(f"\nRetraining best trial #{study.best_trial.number} on train/val …")
    return train(
        epochs=params["epochs"],
        lr=params["lr"],
        weight_decay=params["weight_decay"],
        batch_size=params["batch_size"],
        output_dim=params["output_dim"],
        dropout=params["dropout"],
        tower_hidden=params["tower_hidden"],
        patience=params["patience"],
        device_name=device_name,
        save_dir=save_dir,
        loss_fn="sampled_softmax",
        seed=42,
        save_checkpoint=True,
        evaluate_test=True,
        dataset=dataset,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Optuna tuning for the two-tower recommender")
    parser.add_argument("--n-trials", type=int, default=60)
    parser.add_argument("--max-epochs", type=int, default=20,
                        help="upper bound for the per-trial epoch search space")
    parser.add_argument("--max-users", type=int, default=None,
                        help="cap validation users during the search (speed); None = all")
    parser.add_argument("--n-seeds", type=int, default=1,
                        help="seeds averaged per trial to damp small-cohort noise")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--storage", type=str, default=None,
                        help="Optuna storage URL (default: sqlite in models/checkpoints/)")
    parser.add_argument("--study-name", type=str, default=STUDY_NAME)
    parser.add_argument("--retrain-best", action="store_true",
                        help="skip the search; retrain the best trial from storage")
    args = parser.parse_args()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    STUDY_DIR.mkdir(parents=True, exist_ok=True)
    storage = args.storage or f"sqlite:///{(STUDY_DIR / 'optuna_filmfinder.db').as_posix()}"

    study = build_study(storage, args.study_name)

    print("Building dataset …")
    dataset = build_dataset()

    if not args.retrain_best:
        objective = make_objective(
            dataset,
            device_name=args.device,
            max_epochs=args.max_epochs,
            max_users=args.max_users,
            seeds=tuple(42 + i for i in range(args.n_seeds)),
        )

        # Show the trial-level objective values without flooding the console.
        def optuna_callback(study_: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
            value = "pruned" if trial.state == optuna.trial.TrialState.PRUNED else f"{trial.value:.4f}"
            print(f"[trial {trial.number:>3}] warm/NDCG@10 = {value}")

        study.optimize(
            objective,
            n_trials=args.n_trials,
            callbacks=[optuna_callback],
        )

    print_best(study)

    if args.retrain_best:
        results = retrain_best(study, dataset, args.device, STUDY_DIR)
        print(f"\nTest warm/NDCG@10: {results.get('warm/NDCG@10')}")
    else:
        print(
            "\nSearch complete. Run `python -m models.tune --retrain-best` to\n"
            "retrain the best config and evaluate on the held-out test split."
        )


if __name__ == "__main__":
    main()
