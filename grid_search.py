# grid_search.py
import json
import csv
import time
from pathlib import Path
from itertools import product

from train_rnn import TrainConfig, train


def grid_search_combined():
    # You can shrink/expand this list whenever you want.
    rnn_types = ["lstm", "gru"]
    hidden_dims = [64, 128, 256]
    num_layers = [1, 2]
    dropouts = [0.2, 0.4]
    lrs = [1e-3, 5e-4]
    batch_sizes = [16, 32]
    bidirs = [False, True]

    # Grid list so we can show "how much left"
    combos = list(product(rnn_types, hidden_dims, num_layers, dropouts, lrs, batch_sizes, bidirs))
    total = len(combos)

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    csv_path = results_dir / "combined_grid_results.csv"
    best_json_path = results_dir / "combined_best_config.json"

    best_acc, best_cfg = -1.0, None

    start_time = time.time()

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "trial", "total",
            "rnn_type", "hidden_dim", "num_layers", "dropout",
            "lr", "batch_size", "bidirectional",
            "epochs", "best_test_acc", "run_tag"
        ])

        for i, (rnn_type, h, layers, drop, lr, bs, bi) in enumerate(combos, start=1):
            elapsed = time.time() - start_time
            avg_per = elapsed / max(i, 1)
            remaining = avg_per * (total - i)

            run_tag = f"grid_combined_{rnn_type}_h{h}_l{layers}_d{drop}_lr{lr}_bs{bs}_bi{int(bi)}"

            print("\n" + "=" * 90)
            print(f"[combined] Trial {i}/{total}  (elapsed: {elapsed/60:.1f} min, left: {remaining/60:.1f} min)")
            print(run_tag)

            cfg = TrainConfig(
                features_dir="data/features/asl_combined",
                label_mode="combined",
                epochs=12,
                rnn_type=rnn_type,
                hidden_dim=h,
                num_layers=layers,
                dropout=drop,
                lr=lr,
                batch_size=bs,
                bidirectional=bi,
                seed=42,
                resume=False,
                run_tag=run_tag,
                write_cm=False,
            )

            acc = train(cfg)

            writer.writerow([i, total, rnn_type, h, layers, drop, lr, bs, bi, cfg.epochs, acc, run_tag])
            f.flush()

            if acc > best_acc:
                best_acc, best_cfg = acc, cfg
                print(f">>> NEW BEST: acc={best_acc:.3f} tag={run_tag}")

                # Save best immediately (so if you stop, you keep progress)
                with open(best_json_path, "w", encoding="utf-8") as jf:
                    json.dump(best_cfg.__dict__, jf, indent=4)

    print("\n" + "#" * 90)
    print(f"BEST (combined): acc={best_acc:.3f}")
    print(best_cfg)

    # Ensure best config is saved at the end too
    if best_cfg is not None:
        with open(best_json_path, "w", encoding="utf-8") as jf:
            json.dump(best_cfg.__dict__, jf, indent=4)
        print(f"Saved best config -> {best_json_path}")


def main():
    grid_search_combined()


if __name__ == "__main__":
    main()