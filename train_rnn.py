#!/usr/bin/env python3
"""
train_rnn.py

Train an RNN classifier on ASL trajectory features.

Supports:
- Combined dataset (letters + words) as ONE classification task (39 classes):
    labels become: letter_a, letter_b, ..., word_brother, word_call, ...
- Train/test dirs must exist under each features dir:
    data/features/asl_letters/{train,test}/...
    data/features/asl_words/{train,test}/...

Adds:
- train + test loss/accuracy per epoch
- confusion matrix (best epoch) printed to console (optional)
- per-class accuracy + top confusions (optional)
- saves confusion matrix CSV (optional)
- checkpoint resume (model + optimizer + epoch + best_cm)
- run_tag support so grid_search won't overwrite checkpoints
- resume safety: only resumes if checkpoint hyperparams match current cfg
"""

import argparse
import json
import re
import string
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Tuple, Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset



# -----------------------------
# File discovery
# -----------------------------
def load_split_files(features_dir: str) -> Tuple[List[Path], List[Path]]:
    train_dir = Path(features_dir) / "train"
    test_dir = Path(features_dir) / "test"

    train_files = sorted(train_dir.rglob("*.npy"))
    test_files = sorted(test_dir.rglob("*.npy"))

    if not train_files:
        raise FileNotFoundError(f"No train .npy files in {train_dir} (recursive search found 0)")
    if not test_files:
        raise FileNotFoundError(f"No test .npy files in {test_dir} (recursive search found 0)")

    return train_files, test_files


def load_combined_files(letters_dir: str, words_dir: str) -> Tuple[List[Path], List[Path]]:
    lt_train, lt_test = load_split_files(letters_dir)
    wd_train, wd_test = load_split_files(words_dir)
    return (lt_train + wd_train), (lt_test + wd_test)


# -----------------------------
# Label parsing
# -----------------------------
def label_fn(p: Path) -> str:
    return p.parent.name.lower()

def build_label_map(files: List[Path], label_fn: Callable[[Path], str]) -> Dict[str, int]:
    labels = sorted({label_fn(f) for f in files})
    return {lbl: i for i, lbl in enumerate(labels)}


# -----------------------------
# Dataset
# -----------------------------
class ASLSequenceDataset(Dataset):
    def __init__(self, files: List[Path], label2idx: Dict[str, int], label_fn: Callable[[Path], str]):
        self.files = files
        self.label2idx = label2idx
        self.label_fn = label_fn

        x0 = np.load(self.files[0])
        if x0.ndim == 1:
            x0 = x0[None, :]
        if x0.ndim != 2:
            raise ValueError(f"Expected array (T,F) or (F,). Got {x0.shape} from {self.files[0]}")
        self.T, self.F = x0.shape

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        p = self.files[idx]
        x = np.load(p)
        if x.ndim == 1:
            x = x[None, :]
        if x.ndim != 2:
            raise ValueError(f"Expected array (T,F) or (F,). Got {x.shape} from {p}")
        if x.shape[1] != self.F:
            raise ValueError(f"Feature dim mismatch in {p}: expected F={self.F}, got {x.shape[1]}")
        x = x.astype(np.float32, copy=False)

        y_label = self.label_fn(p)
        y = self.label2idx[y_label]
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


def seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)


# -----------------------------
# Model
# -----------------------------
class RNNClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        rnn_type: str,
        dropout: float,
        num_classes: int,
        bidirectional: bool,
    ):
        super().__init__()
        rnn_type = rnn_type.lower()
        if rnn_type not in {"lstm", "gru"}:
            raise ValueError("rnn_type must be 'lstm' or 'gru'")

        rnn_cls = nn.LSTM if rnn_type == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(out_dim, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        last = out[:, -1, :]
        return self.head(last)


# -----------------------------
# Evaluation helpers
# -----------------------------
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str, num_classes: int):
    model.eval()
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    total = 0
    correct = 0
    total_loss = 0.0
    loss_fn = nn.CrossEntropyLoss(reduction="sum")

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)

        total_loss += loss_fn(logits, y).item()
        pred = logits.argmax(dim=1)

        correct += (pred == y).sum().item()
        total += y.numel()

        for t, p in zip(y.view(-1).tolist(), pred.view(-1).tolist()):
            cm[t, p] += 1

    acc = correct / max(total, 1)
    avg_loss = total_loss / max(total, 1)
    return acc, avg_loss, cm


def print_confusion_matrix(cm: np.ndarray, idx2label: Dict[int, str], max_classes: int = 30) -> None:
    labels = [idx2label[i] for i in range(cm.shape[0])]
    C = cm.shape[0]
    show = min(C, max_classes)

    head = "true\\pred " + " ".join([f"{labels[j]:>10s}" for j in range(show)])
    print(head)
    for i in range(show):
        row = " ".join([f"{cm[i, j]:10d}" for j in range(show)])
        print(f"{labels[i]:>10s} {row}")

    if C > show:
        print(f"... (showing {show}/{C} classes; increase max_classes to print more)")


def confusion_matrix_report(cm: np.ndarray, idx2label: Dict[int, str], top_k: int = 15) -> str:
    C = cm.shape[0]
    lines: List[str] = []

    lines.append("Per-class accuracy (sorted worst → best):")
    per_class = []
    for i in range(C):
        true_count = int(cm[i].sum())
        correct = int(cm[i, i])
        acc = (correct / true_count) if true_count > 0 else float("nan")
        per_class.append((acc, true_count, idx2label[i]))
    per_class.sort(key=lambda x: (x[0] if not np.isnan(x[0]) else -1.0))

    for acc, n, lbl in per_class:
        if np.isnan(acc):
            lines.append(f"  {lbl:>16s}: n={n:4d} acc=NA")
        else:
            lines.append(f"  {lbl:>16s}: n={n:4d} acc={acc*100:6.2f}%")

    confusions = []
    for i in range(C):
        for j in range(C):
            if i == j:
                continue
            cnt = int(cm[i, j])
            if cnt > 0:
                confusions.append((cnt, i, j))
    confusions.sort(reverse=True)

    lines.append("")
    lines.append(f"Top {min(top_k, len(confusions))} confusions (true → pred : count):")
    for k, (cnt, i, j) in enumerate(confusions[:top_k], start=1):
        lines.append(f"  {k:02d}. {idx2label[i]} → {idx2label[j]} : {cnt}")

    return "\n".join(lines)


# -----------------------------
# Config / checkpoint helpers
# -----------------------------
@dataclass
class TrainConfig:
    # Single combined directory
    features_dir: str = "data/features/asl_combined"
    label_mode: str = "combined"

    epochs: int = 20
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4

    rnn_type: str = "lstm"
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.2
    bidirectional: bool = False

    seed: int = 42
    num_workers: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    resume: bool = True
    run_tag: str = ""
    write_cm: bool = True

def _sanitize_tag(tag: str) -> str:
    if not tag:
        return ""
    safe = []
    for ch in tag:
        if ch.isalnum() or ch in ("-", "_", "."):
            safe.append(ch)
        else:
            safe.append("_")
    return "".join(safe)[:120]


def _ckpt_paths(cfg: TrainConfig) -> Tuple[Path, Path, Path]:
    save_dir = Path("models")
    save_dir.mkdir(exist_ok=True)

    tag = _sanitize_tag(cfg.run_tag)
    suffix = f"_{tag}" if tag else ""

    ckpt_path = save_dir / f"{cfg.label_mode.lower()}_rnn_best{suffix}.pt"
    cm_csv = save_dir / f"{cfg.label_mode.lower()}_confusion_matrix{suffix}.csv"
    return ckpt_path, cm_csv, save_dir


def _resume_compat_key(cfg: TrainConfig) -> Dict[str, object]:
    """
    If these fields differ, we DO NOT resume (prevents the state_dict mismatch
    you hit earlier when hyperparams changed).
    """
    return {
        "label_mode": cfg.label_mode,
        "rnn_type": cfg.rnn_type,
        "hidden_dim": cfg.hidden_dim,
        "num_layers": cfg.num_layers,
        "dropout": cfg.dropout,
        "bidirectional": cfg.bidirectional,
        "batch_size": cfg.batch_size,
        "lr": cfg.lr,
        "weight_decay": cfg.weight_decay,
    }


def load_checkpoint_if_available(
    ckpt_path: Path,
    model: nn.Module,
    opt: torch.optim.Optimizer,
    cfg: TrainConfig,
):
    ckpt = torch.load(ckpt_path, map_location=cfg.device)

    old_cfg = ckpt.get("config", {})
    want = _resume_compat_key(cfg)
    got = {k: old_cfg.get(k, None) for k in want.keys()}

    if got != want:
        print(f"Found checkpoint but hyperparams changed — NOT resuming from {ckpt_path}")
        print("  checkpoint:", got)
        print("  current:   ", want)
        return 1, 0.0, None  # fresh start

    model.load_state_dict(ckpt["model_state_dict"])
    if "optimizer_state_dict" in ckpt:
        opt.load_state_dict(ckpt["optimizer_state_dict"])

    start_epoch = int(ckpt.get("epoch", 0)) + 1
    best = float(ckpt.get("best_accuracy", 0.0))
    best_cm = ckpt.get("best_cm", None)
    if best_cm is not None:
        best_cm = np.array(best_cm, dtype=np.int64)

    print(f"Resumed from {ckpt_path} (start_epoch={start_epoch}, best_test_acc={best:.3f})")
    return start_epoch, best, best_cm


def load_best_config_from_grid() -> Optional[dict]:
    path = Path("results") / "combined_best_config.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# -----------------------------
# Train
# -----------------------------
def train(cfg: TrainConfig) -> float:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if cfg.device.startswith("cuda"):
        torch.cuda.manual_seed_all(cfg.seed)

    # Combined dataset
    train_files, test_files = load_split_files(cfg.features_dir)
    label_fn = lambda p: p.parent.name.lower()

    label2idx = build_label_map(train_files + test_files, label_fn)
    idx2label = {v: k for k, v in label2idx.items()}
    num_classes = len(label2idx)

    train_ds = ASLSequenceDataset(train_files, label2idx, label_fn)
    test_ds = ASLSequenceDataset(test_files, label2idx, label_fn)

    print(f"\n[{cfg.label_mode}] classes={num_classes}  seq_len={train_ds.T}  feat_dim={train_ds.F}")
    preview = list(label2idx.items())[:12]
    print(f"[{cfg.label_mode}] label2idx preview (first 12): {preview}\n")

    g = torch.Generator()
    g.manual_seed(cfg.seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        worker_init_fn=seed_worker if cfg.num_workers > 0 else None,
        generator=g,
        pin_memory=cfg.device.startswith("cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        worker_init_fn=seed_worker if cfg.num_workers > 0 else None,
        pin_memory=cfg.device.startswith("cuda"),
    )

    model = RNNClassifier(
        input_dim=train_ds.F,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        rnn_type=cfg.rnn_type,
        dropout=cfg.dropout,
        num_classes=num_classes,
        bidirectional=cfg.bidirectional,
    ).to(cfg.device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    ckpt_path, cm_csv_path, _ = _ckpt_paths(cfg)

    start_epoch = 1
    best = 0.0
    best_cm = None
    best_state = None

    if cfg.resume and ckpt_path.exists():
        start_epoch, best, best_cm_loaded = load_checkpoint_if_available(ckpt_path, model, opt, cfg)
        if best_cm_loaded is not None:
            best_cm = best_cm_loaded

    for ep in range(start_epoch, cfg.epochs + 1):
        model.train()
        total_loss = 0.0

        for x, y in train_loader:
            x, y = x.to(cfg.device), y.to(cfg.device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            total_loss += loss.item() * x.size(0)

        train_loss = total_loss / max(len(train_ds), 1)
        train_acc, _, _ = evaluate(model, train_loader, cfg.device, num_classes)
        test_acc, test_loss, cm = evaluate(model, test_loader, cfg.device, num_classes)

        if test_acc > best:
            best = test_acc
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            best_cm = cm.copy()

            torch.save(
                {
                    "model_state_dict": best_state,
                    "optimizer_state_dict": opt.state_dict(),
                    "epoch": ep,
                    "best_accuracy": best,
                    "best_cm": best_cm.tolist(),
                    "config": cfg.__dict__,
                    "label2idx": label2idx,
                    "num_classes": num_classes,
                    "input_dim": train_ds.F,
                    "seq_len": train_ds.T,
                },
                ckpt_path,
            )

        print(
            f"[{cfg.label_mode}] epoch {ep:03d}/{cfg.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
            f"test_loss={test_loss:.4f} test_acc={test_acc:.3f}"
        )

    print(f"\nSaved best model to {ckpt_path}")
    print(f"[{cfg.label_mode}] BEST test_acc={best:.3f}")

    # Confusion matrix ONLY if write_cm True
    if cfg.write_cm and best_cm is not None:
        print(f"\n[{cfg.label_mode}] Confusion Matrix (best epoch):")
        print_confusion_matrix(best_cm, idx2label, max_classes=30)
        print("\n" + confusion_matrix_report(best_cm, idx2label, top_k=20))

        labels = [idx2label[i] for i in range(num_classes)]
        with open(cm_csv_path, "w", encoding="utf-8") as f:
            f.write("," + ",".join(labels) + "\n")
            for i, lbl in enumerate(labels):
                f.write(lbl + "," + ",".join(str(x) for x in best_cm[i].tolist()) + "\n")
        print(f"\nSaved confusion matrix CSV to {cm_csv_path}")

    return best


# -----------------------------
# CLI
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--no-resume", action="store_true", help="Do NOT resume from checkpoint")
    ap.add_argument("--fresh", action="store_true", help="Force fresh start (ignores checkpoint even if compatible)")
    ap.add_argument("--use-grid", action="store_true", help="Load results/combined_best_config.json hyperparams")
    args = ap.parse_args()

    cfg = TrainConfig(epochs=args.epochs, resume=not args.no_resume, write_cm=True, run_tag="")

    if args.use_grid:
        best = load_best_config_from_grid()
        if best is None:
            print("No results/combined_best_config.json found. Run: python grid_search.py")
        else:
            # Apply the grid-found hyperparams to this training run
            for k in [
                "rnn_type", "hidden_dim", "num_layers", "dropout",
                "lr", "batch_size", "bidirectional", "weight_decay",
            ]:
                if k in best:
                    setattr(cfg, k, best[k])

            print("Loaded grid best hyperparams from results/combined_best_config.json")

    if args.fresh:
        cfg.resume = False 

    train(cfg)


if __name__ == "__main__":
    main()