#!/usr/bin/env python3
"""
Two-stage hyperparameter search for combined ASL RNN training.

Stage 1: random search over a broad space.
Stage 2: focused local search around top Stage 1 configs.

Each config is evaluated across multiple seeds and ranked by mean validation
accuracy (tie-break: mean validation macro-F1).
"""

import argparse
import csv
import hashlib
import json
import random
import statistics
import time
from itertools import product
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from train_rnn import TrainConfig, train


RNN_TYPES = ["gru", "lstm"]
HIDDEN_DIMS = [64, 96, 128, 192, 256]
NUM_LAYERS = [1, 2]
DROPOUTS = [0.1, 0.2, 0.3, 0.4, 0.5]
LRS = [1e-4, 2e-4, 5e-4, 1e-3, 2e-3]
BATCH_SIZES = [16, 32]
BIDIRECTIONAL = [False, True]
WEIGHT_DECAYS = [0.0, 1e-5, 1e-4, 5e-4, 1e-3]


def parse_seeds(seeds_raw: str) -> List[int]:
    seeds = []
    for item in seeds_raw.split(","):
        item = item.strip()
        if not item:
            continue
        seeds.append(int(item))
    if not seeds:
        raise ValueError("No valid seeds provided.")
    return seeds


def config_key(cfg: Dict[str, object]) -> Tuple[object, ...]:
    return (
        cfg["rnn_type"],
        cfg["hidden_dim"],
        cfg["num_layers"],
        cfg["dropout"],
        cfg["lr"],
        cfg["batch_size"],
        cfg["bidirectional"],
        cfg["weight_decay"],
    )


def config_hash(cfg: Dict[str, object]) -> str:
    raw = json.dumps(cfg, sort_keys=True)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]


def read_checkpoint_metrics(run_tag: str) -> Optional[Dict[str, float]]:
    ckpt_path = Path("models") / f"combined_rnn_best_{run_tag}.pt"
    if not ckpt_path.exists():
        return None
    try:
        import torch

        ckpt = torch.load(ckpt_path, map_location="cpu")
    except Exception:
        return None

    return {
        "best_selection_accuracy": float(ckpt.get("best_selection_accuracy", 0.0)),
        "best_test_accuracy_at_selection": float(ckpt.get("best_test_accuracy_at_selection", 0.0)),
        "best_val_macro_f1": float(ckpt.get("best_val_macro_f1", 0.0)),
        "best_epoch": int(ckpt.get("best_epoch", ckpt.get("epoch", 0))),
    }


def sample_random_config(rng: random.Random) -> Dict[str, object]:
    return {
        "rnn_type": rng.choice(RNN_TYPES),
        "hidden_dim": rng.choice(HIDDEN_DIMS),
        "num_layers": rng.choice(NUM_LAYERS),
        "dropout": rng.choice(DROPOUTS),
        "lr": rng.choice(LRS),
        "batch_size": rng.choice(BATCH_SIZES),
        "bidirectional": rng.choice(BIDIRECTIONAL),
        "weight_decay": rng.choice(WEIGHT_DECAYS),
    }


def neighbor_values(space: List[object], value: object) -> List[object]:
    idx = space.index(value)
    lo = max(0, idx - 1)
    hi = min(len(space), idx + 2)
    return space[lo:hi]


def focused_candidates(base_cfg: Dict[str, object]) -> List[Dict[str, object]]:
    hidden_choices = neighbor_values(HIDDEN_DIMS, base_cfg["hidden_dim"])
    dropout_choices = neighbor_values(DROPOUTS, base_cfg["dropout"])
    lr_choices = neighbor_values(LRS, base_cfg["lr"])
    wd_choices = neighbor_values(WEIGHT_DECAYS, base_cfg["weight_decay"])

    configs: List[Dict[str, object]] = []
    for h, d, lr, wd in product(hidden_choices, dropout_choices, lr_choices, wd_choices):
        cfg = dict(base_cfg)
        cfg["hidden_dim"] = h
        cfg["dropout"] = d
        cfg["lr"] = lr
        cfg["weight_decay"] = wd
        configs.append(cfg)
    return configs


def run_config_across_seeds(
    cfg: Dict[str, object],
    seeds: List[int],
    epochs: int,
    val_ratio: float,
    patience: int,
    min_delta: float,
    trial_label: str,
    hierarchical: bool,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    seed_rows: List[Dict[str, object]] = []

    print(f"Config: {cfg}")
    for seed in seeds:
        run_tag = f"{trial_label}_{config_hash(cfg)}_s{seed}"
        train_cfg = TrainConfig(
            features_dir="data/features/asl_combined",
            label_mode="combined",
            epochs=epochs,
            rnn_type=cfg["rnn_type"],
            hidden_dim=cfg["hidden_dim"],
            num_layers=cfg["num_layers"],
            dropout=cfg["dropout"],
            lr=cfg["lr"],
            batch_size=cfg["batch_size"],
            bidirectional=cfg["bidirectional"],
            weight_decay=cfg["weight_decay"],
            hierarchical=hierarchical,
            seed=seed,
            resume=False,
            run_tag=run_tag,
            write_cm=False,
            selection_split="val",
            val_ratio=val_ratio,
            early_stopping_patience=patience,
            early_stopping_min_delta=min_delta,
        )

        best_val_acc = float(train(train_cfg))
        ckpt_metrics = read_checkpoint_metrics(run_tag) or {}

        seed_row = {
            "trial_label": trial_label,
            "seed": seed,
            "run_tag": run_tag,
            "best_val_acc": best_val_acc,
            "best_val_macro_f1": float(ckpt_metrics.get("best_val_macro_f1", 0.0)),
            "test_acc_at_best_val": float(ckpt_metrics.get("best_test_accuracy_at_selection", 0.0)),
            "best_epoch": int(ckpt_metrics.get("best_epoch", 0)),
        }
        seed_rows.append(seed_row)
        print(
            f"  seed={seed} val_acc={seed_row['best_val_acc']:.4f} "
            f"val_macro_f1={seed_row['best_val_macro_f1']:.4f} "
            f"test_at_best_val={seed_row['test_acc_at_best_val']:.4f} "
            f"best_epoch={seed_row['best_epoch']}"
        )

    val_accs = [r["best_val_acc"] for r in seed_rows]
    val_macro_f1s = [r["best_val_macro_f1"] for r in seed_rows]
    test_accs = [r["test_acc_at_best_val"] for r in seed_rows]
    best_epochs = [r["best_epoch"] for r in seed_rows]

    summary = {
        "config": cfg,
        "trial_label": trial_label,
        "n_seeds": len(seed_rows),
        "mean_val_acc": statistics.mean(val_accs),
        "std_val_acc": statistics.pstdev(val_accs) if len(val_accs) > 1 else 0.0,
        "mean_val_macro_f1": statistics.mean(val_macro_f1s),
        "std_val_macro_f1": statistics.pstdev(val_macro_f1s) if len(val_macro_f1s) > 1 else 0.0,
        "mean_test_acc_at_best_val": statistics.mean(test_accs),
        "std_test_acc_at_best_val": statistics.pstdev(test_accs) if len(test_accs) > 1 else 0.0,
        "mean_best_epoch": statistics.mean(best_epochs),
    }

    return summary, seed_rows


def better_than(a: Dict[str, object], b: Optional[Dict[str, object]]) -> bool:
    if b is None:
        return True
    if a["mean_val_acc"] != b["mean_val_acc"]:
        return a["mean_val_acc"] > b["mean_val_acc"]
    return a["mean_val_macro_f1"] > b["mean_val_macro_f1"]


def save_best_config(best_summary: Dict[str, object], seeds: List[int], args: argparse.Namespace) -> None:
    out = dict(best_summary["config"])
    out.update(
        {
            "hierarchical": bool(args.hierarchical),
            "search_stage": best_summary["stage"],
            "search_trial_label": best_summary["trial_label"],
            "search_mean_val_acc": best_summary["mean_val_acc"],
            "search_std_val_acc": best_summary["std_val_acc"],
            "search_mean_val_macro_f1": best_summary["mean_val_macro_f1"],
            "search_std_val_macro_f1": best_summary["std_val_macro_f1"],
            "search_mean_test_acc_at_best_val": best_summary["mean_test_acc_at_best_val"],
            "search_std_test_acc_at_best_val": best_summary["std_test_acc_at_best_val"],
            "search_mean_best_epoch": best_summary["mean_best_epoch"],
            "search_seeds": seeds,
            "epochs": args.epochs,
            "selection_split": "val",
            "val_ratio": args.val_ratio,
            "early_stopping_patience": args.patience,
            "early_stopping_min_delta": args.min_delta,
        }
    )

    best_json_path = Path("results") / "combined_best_config.json"
    with open(best_json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=4)
    print(f"Saved best config -> {best_json_path}")


def run_search(args: argparse.Namespace) -> None:
    seeds = parse_seeds(args.seeds)
    rng = random.Random(args.search_seed)

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    aggregate_csv_path = results_dir / "combined_grid_results.csv"
    seed_csv_path = results_dir / "combined_grid_seed_results.csv"

    seen_configs = set()
    all_summaries: List[Dict[str, object]] = []
    best_summary: Optional[Dict[str, object]] = None

    start_time = time.time()

    with open(aggregate_csv_path, "w", newline="", encoding="utf-8") as agg_f, open(
        seed_csv_path, "w", newline="", encoding="utf-8"
    ) as seed_f:
        agg_writer = csv.writer(agg_f)
        seed_writer = csv.writer(seed_f)

        agg_writer.writerow(
            [
                "stage",
                "trial_label",
                "rnn_type",
                "hierarchical",
                "hidden_dim",
                "num_layers",
                "dropout",
                "lr",
                "batch_size",
                "bidirectional",
                "weight_decay",
                "epochs",
                "patience",
                "min_delta",
                "n_seeds",
                "mean_val_acc",
                "std_val_acc",
                "mean_val_macro_f1",
                "std_val_macro_f1",
                "mean_test_acc_at_best_val",
                "std_test_acc_at_best_val",
                "mean_best_epoch",
            ]
        )
        seed_writer.writerow(
            [
                "stage",
                "trial_label",
                "seed",
                "run_tag",
                "best_val_acc",
                "best_val_macro_f1",
                "test_acc_at_best_val",
                "best_epoch",
            ]
        )

        # Stage 1: random search
        print("\n" + "#" * 90)
        print(f"Stage 1 random search: {args.stage1_trials} unique trial(s), seeds={seeds}")
        print("#" * 90)

        stage1_configs: List[Dict[str, object]] = []
        while len(stage1_configs) < args.stage1_trials:
            cfg = sample_random_config(rng)
            key = config_key(cfg)
            if key in seen_configs:
                continue
            seen_configs.add(key)
            stage1_configs.append(cfg)

        for i, cfg in enumerate(stage1_configs, start=1):
            elapsed = time.time() - start_time
            avg_per = elapsed / max(len(all_summaries), 1)
            print("\n" + "=" * 90)
            print(
                f"[Stage1] trial {i}/{len(stage1_configs)} "
                f"(elapsed={elapsed/60:.1f}m, avg/trial={avg_per/60:.1f}m)"
            )

            trial_label = f"random_{i:03d}"
            summary, seed_rows = run_config_across_seeds(
                cfg=cfg,
                seeds=seeds,
                epochs=args.epochs,
                val_ratio=args.val_ratio,
                patience=args.patience,
                min_delta=args.min_delta,
                trial_label=trial_label,
                hierarchical=bool(args.hierarchical),
            )
            summary["stage"] = "random"
            all_summaries.append(summary)

            agg_writer.writerow(
                [
                    summary["stage"],
                    summary["trial_label"],
                    cfg["rnn_type"],
                    bool(args.hierarchical),
                    cfg["hidden_dim"],
                    cfg["num_layers"],
                    cfg["dropout"],
                    cfg["lr"],
                    cfg["batch_size"],
                    cfg["bidirectional"],
                    cfg["weight_decay"],
                    args.epochs,
                    args.patience,
                    args.min_delta,
                    summary["n_seeds"],
                    summary["mean_val_acc"],
                    summary["std_val_acc"],
                    summary["mean_val_macro_f1"],
                    summary["std_val_macro_f1"],
                    summary["mean_test_acc_at_best_val"],
                    summary["std_test_acc_at_best_val"],
                    summary["mean_best_epoch"],
                ]
            )
            for seed_row in seed_rows:
                seed_writer.writerow(
                    [
                        summary["stage"],
                        summary["trial_label"],
                        seed_row["seed"],
                        seed_row["run_tag"],
                        seed_row["best_val_acc"],
                        seed_row["best_val_macro_f1"],
                        seed_row["test_acc_at_best_val"],
                        seed_row["best_epoch"],
                    ]
                )

            agg_f.flush()
            seed_f.flush()

            if better_than(summary, best_summary):
                best_summary = summary
                print(
                    f">>> NEW BEST [{summary['stage']}] "
                    f"mean_val_acc={summary['mean_val_acc']:.4f} "
                    f"mean_val_macro_f1={summary['mean_val_macro_f1']:.4f}"
                )
                save_best_config(best_summary, seeds, args)

        # Stage 2: focused search around top configs
        ranked_stage1 = sorted(
            all_summaries,
            key=lambda s: (s["mean_val_acc"], s["mean_val_macro_f1"]),
            reverse=True,
        )
        top_summaries = ranked_stage1[: min(args.topk, len(ranked_stage1))]

        candidate_configs: List[Dict[str, object]] = []
        focused_seen = set()
        for s in top_summaries:
            base_cfg = s["config"]
            neighborhood = focused_candidates(base_cfg)
            rng.shuffle(neighborhood)

            picked = 0
            for cfg in neighborhood:
                key = config_key(cfg)
                if key in seen_configs or key in focused_seen:
                    continue
                focused_seen.add(key)
                candidate_configs.append(cfg)
                picked += 1
                if picked >= args.focused_per_top:
                    break

        if args.max_focused_trials is not None:
            candidate_configs = candidate_configs[: args.max_focused_trials]

        print("\n" + "#" * 90)
        print(
            f"Stage 2 focused search: {len(candidate_configs)} trial(s) from top {len(top_summaries)} "
            f"Stage 1 config(s)"
        )
        print("#" * 90)

        for i, cfg in enumerate(candidate_configs, start=1):
            seen_configs.add(config_key(cfg))
            elapsed = time.time() - start_time
            avg_per = elapsed / max(len(all_summaries), 1)
            print("\n" + "=" * 90)
            print(
                f"[Stage2] trial {i}/{len(candidate_configs)} "
                f"(elapsed={elapsed/60:.1f}m, avg/trial={avg_per/60:.1f}m)"
            )

            trial_label = f"focused_{i:03d}"
            summary, seed_rows = run_config_across_seeds(
                cfg=cfg,
                seeds=seeds,
                epochs=args.epochs,
                val_ratio=args.val_ratio,
                patience=args.patience,
                min_delta=args.min_delta,
                trial_label=trial_label,
                hierarchical=bool(args.hierarchical),
            )
            summary["stage"] = "focused"
            all_summaries.append(summary)

            agg_writer.writerow(
                [
                    summary["stage"],
                    summary["trial_label"],
                    cfg["rnn_type"],
                    bool(args.hierarchical),
                    cfg["hidden_dim"],
                    cfg["num_layers"],
                    cfg["dropout"],
                    cfg["lr"],
                    cfg["batch_size"],
                    cfg["bidirectional"],
                    cfg["weight_decay"],
                    args.epochs,
                    args.patience,
                    args.min_delta,
                    summary["n_seeds"],
                    summary["mean_val_acc"],
                    summary["std_val_acc"],
                    summary["mean_val_macro_f1"],
                    summary["std_val_macro_f1"],
                    summary["mean_test_acc_at_best_val"],
                    summary["std_test_acc_at_best_val"],
                    summary["mean_best_epoch"],
                ]
            )
            for seed_row in seed_rows:
                seed_writer.writerow(
                    [
                        summary["stage"],
                        summary["trial_label"],
                        seed_row["seed"],
                        seed_row["run_tag"],
                        seed_row["best_val_acc"],
                        seed_row["best_val_macro_f1"],
                        seed_row["test_acc_at_best_val"],
                        seed_row["best_epoch"],
                    ]
                )

            agg_f.flush()
            seed_f.flush()

            if better_than(summary, best_summary):
                best_summary = summary
                print(
                    f">>> NEW BEST [{summary['stage']}] "
                    f"mean_val_acc={summary['mean_val_acc']:.4f} "
                    f"mean_val_macro_f1={summary['mean_val_macro_f1']:.4f}"
                )
                save_best_config(best_summary, seeds, args)

    if best_summary is None:
        raise RuntimeError("Search finished without any evaluated configuration.")

    total_elapsed = time.time() - start_time
    print("\n" + "#" * 90)
    print(
        f"BEST [{best_summary['stage']}:{best_summary['trial_label']}] "
        f"mean_val_acc={best_summary['mean_val_acc']:.4f} "
        f"mean_val_macro_f1={best_summary['mean_val_macro_f1']:.4f} "
        f"mean_test_acc_at_best_val={best_summary['mean_test_acc_at_best_val']:.4f}"
    )
    print(f"Total elapsed: {total_elapsed/60:.1f} min")
    print(f"Saved aggregate results -> {aggregate_csv_path}")
    print(f"Saved per-seed results -> {seed_csv_path}")
    save_best_config(best_summary, seeds, args)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Two-stage multi-seed hyperparameter search for combined ASL RNN training."
    )
    ap.add_argument("--stage1-trials", type=int, default=48, help="Number of random trials in stage 1.")
    ap.add_argument("--topk", type=int, default=5, help="Top stage-1 configs used for focused stage.")
    ap.add_argument(
        "--focused-per-top",
        type=int,
        default=8,
        help="Focused stage trials generated per top stage-1 config.",
    )
    ap.add_argument(
        "--max-focused-trials",
        type=int,
        default=40,
        help="Hard cap on focused stage trial count.",
    )
    ap.add_argument("--seeds", type=str, default="42,43,44", help="Comma-separated random seeds.")
    ap.add_argument("--epochs", type=int, default=30, help="Max epochs per training run.")
    ap.add_argument("--val-ratio", type=float, default=0.2, help="Validation ratio for train/val split.")
    ap.add_argument("--patience", type=int, default=5, help="Early stopping patience.")
    ap.add_argument("--min-delta", type=float, default=1e-4, help="Early stopping min delta.")
    ap.add_argument("--search-seed", type=int, default=1337, help="Seed for search sampling.")
    ap.add_argument(
        "--hierarchical",
        action="store_true",
        help="Use hierarchical shared-backbone model during search.",
    )
    args = ap.parse_args()

    if args.stage1_trials < 1:
        raise ValueError("--stage1-trials must be >= 1")
    if args.topk < 1:
        raise ValueError("--topk must be >= 1")
    if args.focused_per_top < 0:
        raise ValueError("--focused-per-top must be >= 0")
    if args.max_focused_trials is not None and args.max_focused_trials < 0:
        raise ValueError("--max-focused-trials must be >= 0")
    if args.epochs < 1:
        raise ValueError("--epochs must be >= 1")
    if args.patience < 1:
        raise ValueError("--patience must be >= 1")
    if args.min_delta < 0:
        raise ValueError("--min-delta must be >= 0")

    run_search(args)


if __name__ == "__main__":
    main()
