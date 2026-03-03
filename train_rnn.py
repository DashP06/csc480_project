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
import random
from collections import Counter, defaultdict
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
class RNNBackbone(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        rnn_type: str,
        dropout: float,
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
        self.out_dim = hidden_dim * (2 if bidirectional else 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        return self.dropout(out[:, -1, :])


class RNNClassifier(nn.Module):
    """Flat single-head classifier over all classes."""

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
        self.backbone = RNNBackbone(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            rnn_type=rnn_type,
            dropout=dropout,
            bidirectional=bidirectional,
        )
        self.head = nn.Linear(self.backbone.out_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        return self.head(feats)


class HierarchicalRNNClassifier(nn.Module):
    """
    Shared-backbone hierarchical classifier:
      - root_head: letter vs word
      - letter_head: letter_* classes only
      - word_head: word_* classes only
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        rnn_type: str,
        dropout: float,
        num_letter_classes: int,
        num_word_classes: int,
        bidirectional: bool,
    ):
        super().__init__()
        self.backbone = RNNBackbone(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            rnn_type=rnn_type,
            dropout=dropout,
            bidirectional=bidirectional,
        )
        self.root_head = nn.Linear(self.backbone.out_dim, 2)
        self.letter_head = nn.Linear(self.backbone.out_dim, num_letter_classes)
        self.word_head = nn.Linear(self.backbone.out_dim, num_word_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feats = self.backbone(x)
        return self.root_head(feats), self.letter_head(feats), self.word_head(feats)


# -----------------------------
# Evaluation helpers
# -----------------------------
@dataclass
class HierarchyMap:
    letter_indices: List[int]
    word_indices: List[int]
    root_lookup: torch.Tensor
    letter_lookup: torch.Tensor
    word_lookup: torch.Tensor


def build_hierarchy_map(idx2label: Dict[int, str]) -> HierarchyMap:
    num_classes = len(idx2label)
    letter_indices = [i for i in range(num_classes) if idx2label[i].startswith("letter_")]
    word_indices = [i for i in range(num_classes) if idx2label[i].startswith("word_")]
    if not letter_indices or not word_indices:
        raise ValueError("Hierarchical mode requires both letter_* and word_* classes.")

    root_lookup = torch.full((num_classes,), -1, dtype=torch.long)
    letter_lookup = torch.full((num_classes,), -1, dtype=torch.long)
    word_lookup = torch.full((num_classes,), -1, dtype=torch.long)

    for local_idx, global_idx in enumerate(letter_indices):
        root_lookup[global_idx] = 0
        letter_lookup[global_idx] = local_idx
    for local_idx, global_idx in enumerate(word_indices):
        root_lookup[global_idx] = 1
        word_lookup[global_idx] = local_idx

    return HierarchyMap(
        letter_indices=letter_indices,
        word_indices=word_indices,
        root_lookup=root_lookup,
        letter_lookup=letter_lookup,
        word_lookup=word_lookup,
    )


def hierarchical_global_logits(
    root_logits: torch.Tensor,
    letter_logits: torch.Tensor,
    word_logits: torch.Tensor,
    hierarchy: HierarchyMap,
) -> torch.Tensor:
    """
    Convert hierarchical outputs into global class logits via log-prob composition:
      log p(class) = log p(root) + log p(class | root)
    """
    batch = root_logits.size(0)
    num_classes = hierarchy.root_lookup.numel()
    global_logits = root_logits.new_full((batch, num_classes), -1e9)

    root_logp = torch.log_softmax(root_logits, dim=1)
    letter_logp = torch.log_softmax(letter_logits, dim=1)
    word_logp = torch.log_softmax(word_logits, dim=1)

    global_logits[:, hierarchy.letter_indices] = root_logp[:, 0:1] + letter_logp
    global_logits[:, hierarchy.word_indices] = root_logp[:, 1:2] + word_logp
    return global_logits


def hierarchical_batch_loss(
    root_logits: torch.Tensor,
    letter_logits: torch.Tensor,
    word_logits: torch.Tensor,
    y_global: torch.Tensor,
    hierarchy: HierarchyMap,
    loss_root_fn: nn.Module,
    loss_letter_fn: nn.Module,
    loss_word_fn: nn.Module,
) -> Tuple[torch.Tensor, torch.Tensor]:
    root_lookup = hierarchy.root_lookup.to(y_global.device)
    letter_lookup = hierarchy.letter_lookup.to(y_global.device)
    word_lookup = hierarchy.word_lookup.to(y_global.device)

    y_root = root_lookup[y_global]
    if (y_root < 0).any():
        raise RuntimeError("Found class outside hierarchical mapping.")

    loss_root = loss_root_fn(root_logits, y_root)

    letter_mask = y_root == 0
    if letter_mask.any():
        y_letter = letter_lookup[y_global[letter_mask]]
        loss_letter = loss_letter_fn(letter_logits[letter_mask], y_letter)
    else:
        loss_letter = loss_root.new_zeros(())

    word_mask = y_root == 1
    if word_mask.any():
        y_word = word_lookup[y_global[word_mask]]
        loss_word = loss_word_fn(word_logits[word_mask], y_word)
    else:
        loss_word = loss_root.new_zeros(())

    total_loss = loss_root + loss_letter + loss_word
    global_logits = hierarchical_global_logits(root_logits, letter_logits, word_logits, hierarchy)
    return total_loss, global_logits


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    num_classes: int,
    hierarchical: bool = False,
    hierarchy: Optional[HierarchyMap] = None,
    loss_fn: Optional[nn.Module] = None,
    loss_root_fn: Optional[nn.Module] = None,
    loss_letter_fn: Optional[nn.Module] = None,
    loss_word_fn: Optional[nn.Module] = None,
):
    model.eval()
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    total = 0
    correct = 0
    total_loss = 0.0
    if not hierarchical and loss_fn is None:
        loss_fn = nn.CrossEntropyLoss()

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if not hierarchical:
            logits = model(x)
            batch_loss = loss_fn(logits, y)
            pred = logits.argmax(dim=1)
        else:
            if hierarchy is None or loss_root_fn is None or loss_letter_fn is None or loss_word_fn is None:
                raise RuntimeError("Hierarchical evaluate requires hierarchy + all loss functions.")
            root_logits, letter_logits, word_logits = model(x)
            batch_loss, global_logits = hierarchical_batch_loss(
                root_logits,
                letter_logits,
                word_logits,
                y,
                hierarchy,
                loss_root_fn,
                loss_letter_fn,
                loss_word_fn,
            )
            pred = global_logits.argmax(dim=1)

        total_loss += batch_loss.item() * x.size(0)

        correct += (pred == y).sum().item()
        total += y.numel()

        for t, p in zip(y.view(-1).tolist(), pred.view(-1).tolist()):
            cm[t, p] += 1

    acc = correct / max(total, 1)
    avg_loss = total_loss / max(total, 1)
    return acc, avg_loss, cm


def macro_f1_from_cm(cm: np.ndarray) -> float:
    """Compute macro-F1 over classes with at least one true sample."""
    tp = np.diag(cm).astype(np.float64)
    true_count = cm.sum(axis=1).astype(np.float64)
    pred_count = cm.sum(axis=0).astype(np.float64)

    precision = np.divide(tp, pred_count, out=np.zeros_like(tp), where=pred_count > 0)
    recall = np.divide(tp, true_count, out=np.zeros_like(tp), where=true_count > 0)
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) > 0,
    )

    valid = true_count > 0
    if not np.any(valid):
        return 0.0
    return float(f1[valid].mean())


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


def letters_words_accuracy(
    cm: np.ndarray, idx2label: Dict[int, str]
) -> Tuple[Optional[float], Optional[float], int, int, int, int]:
    """
    For combined (letter_* + word_*) labels, compute accuracy on letters vs words separately.
    Returns (letter_acc, word_acc, letter_correct, letter_total, word_correct, word_total).
    If no letter or word classes exist, that accuracy is None and total 0.
    """
    letter_indices = [i for i in range(cm.shape[0]) if idx2label[i].startswith("letter_")]
    word_indices = [i for i in range(cm.shape[0]) if idx2label[i].startswith("word_")]

    def acc_for_indices(indices: List[int]) -> Tuple[Optional[float], int, int]:
        if not indices:
            return None, 0, 0
        correct = sum(int(cm[i, i]) for i in indices)
        total = sum(int(cm[i, :].sum()) for i in indices)
        return (correct / total if total else None, correct, total)

    letter_acc, lc, lt = acc_for_indices(letter_indices)
    word_acc, wc, wt = acc_for_indices(word_indices)
    return letter_acc, word_acc, lc, lt, wc, wt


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
    hierarchical: bool = False

    seed: int = 42
    num_workers: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    selection_split: str = "val"  # "val" (recommended), "test" (legacy), or "train_eval" (final refit)
    val_ratio: float = 0.2
    early_stopping_patience: Optional[int] = None
    early_stopping_min_delta: float = 0.0
    class_balance: bool = False
    label_smoothing: float = 0.0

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
        "hierarchical": cfg.hierarchical,
        "batch_size": cfg.batch_size,
        "lr": cfg.lr,
        "weight_decay": cfg.weight_decay,
        "selection_split": cfg.selection_split,
        "val_ratio": cfg.val_ratio,
        "early_stopping_patience": cfg.early_stopping_patience,
        "early_stopping_min_delta": cfg.early_stopping_min_delta,
        "class_balance": cfg.class_balance,
        "label_smoothing": cfg.label_smoothing,
    }


def split_train_val_files(
    files: List[Path],
    label_fn: Callable[[Path], str],
    val_ratio: float,
    seed: int,
) -> Tuple[List[Path], List[Path]]:
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1). Got {val_ratio}")

    by_label: Dict[str, List[Path]] = defaultdict(list)
    for f in files:
        by_label[label_fn(f)].append(f)

    rng = random.Random(seed)
    train_files: List[Path] = []
    val_files: List[Path] = []

    for label in sorted(by_label.keys()):
        label_files = sorted(by_label[label], key=lambda p: str(p))
        rng.shuffle(label_files)

        # Keep at least one training sample per class when possible.
        n_val = max(1, int(round(len(label_files) * val_ratio))) if len(label_files) >= 2 else 0
        if n_val >= len(label_files):
            n_val = len(label_files) - 1

        val_files.extend(label_files[:n_val])
        train_files.extend(label_files[n_val:])

    if not val_files:
        raise ValueError("Validation split is empty. Increase data size or adjust val_ratio.")

    return train_files, val_files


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

    print(f"Resumed from {ckpt_path} (start_epoch={start_epoch}, best_selection_acc={best:.3f})")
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
    if cfg.early_stopping_patience is not None and cfg.early_stopping_patience < 1:
        raise ValueError("early_stopping_patience must be >= 1 when provided")
    if cfg.early_stopping_min_delta < 0:
        raise ValueError("early_stopping_min_delta must be >= 0")
    if not (0.0 <= cfg.label_smoothing < 1.0):
        raise ValueError("label_smoothing must be in [0.0, 1.0)")

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if cfg.device.startswith("cuda"):
        torch.cuda.manual_seed_all(cfg.seed)

    # Combined dataset
    full_train_files, test_files = load_split_files(cfg.features_dir)
    path_label_fn = lambda p: p.parent.name.lower()

    if cfg.selection_split not in {"test", "val", "train_eval"}:
        raise ValueError(
            f"selection_split must be 'test', 'val', or 'train_eval'. Got {cfg.selection_split}"
        )

    if cfg.selection_split == "val":
        train_files, val_files = split_train_val_files(
            full_train_files, path_label_fn, cfg.val_ratio, cfg.seed
        )
    else:
        train_files = full_train_files
        val_files = None

    label2idx = build_label_map(full_train_files + test_files, path_label_fn)
    idx2label = {v: k for k, v in label2idx.items()}
    num_classes = len(label2idx)

    train_ds = ASLSequenceDataset(train_files, label2idx, path_label_fn)
    test_ds = ASLSequenceDataset(test_files, label2idx, path_label_fn)
    val_ds = ASLSequenceDataset(val_files, label2idx, path_label_fn) if val_files is not None else None

    print(f"\n[{cfg.label_mode}] classes={num_classes}  seq_len={train_ds.T}  feat_dim={train_ds.F}")
    print(
        f"[{cfg.label_mode}] split sizes: train={len(train_ds)} "
        f"{'val=' + str(len(val_ds)) + ' ' if val_ds is not None else ''}test={len(test_ds)}"
    )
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
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            worker_init_fn=seed_worker if cfg.num_workers > 0 else None,
            pin_memory=cfg.device.startswith("cuda"),
        )
        if val_ds is not None
        else None
    )

    hierarchy = build_hierarchy_map(idx2label) if cfg.hierarchical else None

    if cfg.hierarchical:
        if hierarchy is None:
            raise RuntimeError("Hierarchy map is required in hierarchical mode.")
        model = HierarchicalRNNClassifier(
            input_dim=train_ds.F,
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            rnn_type=cfg.rnn_type,
            dropout=cfg.dropout,
            num_letter_classes=len(hierarchy.letter_indices),
            num_word_classes=len(hierarchy.word_indices),
            bidirectional=cfg.bidirectional,
        ).to(cfg.device)
        print(
            f"[{cfg.label_mode}] hierarchical mode enabled: "
            f"letters={len(hierarchy.letter_indices)} words={len(hierarchy.word_indices)}"
        )
    else:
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

    def _inv_freq_weights(counts: np.ndarray) -> torch.Tensor:
        counts = np.clip(counts.astype(np.float32, copy=False), a_min=1.0, a_max=None)
        inv = 1.0 / counts
        inv *= float(len(inv)) / float(inv.sum())
        return torch.tensor(inv, dtype=torch.float32, device=cfg.device)

    flat_loss_fn = None
    loss_root_fn = None
    loss_letter_fn = None
    loss_word_fn = None

    class_counts = Counter(path_label_fn(p) for p in train_files)
    global_counts = np.array([class_counts[idx2label[i]] for i in range(num_classes)], dtype=np.float32)

    if not cfg.hierarchical:
        class_weights = _inv_freq_weights(global_counts) if cfg.class_balance else None
        if class_weights is not None:
            print(
                f"[{cfg.label_mode}] class-balanced loss enabled "
                f"(min_w={class_weights.min().item():.3f}, max_w={class_weights.max().item():.3f})"
            )
        flat_loss_fn = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=cfg.label_smoothing)
    else:
        if hierarchy is None:
            raise RuntimeError("Hierarchy map is required in hierarchical mode.")
        root_weights = None
        letter_weights = None
        word_weights = None
        if cfg.class_balance:
            root_counts = np.array(
                [
                    float(global_counts[hierarchy.letter_indices].sum()),
                    float(global_counts[hierarchy.word_indices].sum()),
                ],
                dtype=np.float32,
            )
            letter_counts = global_counts[hierarchy.letter_indices]
            word_counts = global_counts[hierarchy.word_indices]
            root_weights = _inv_freq_weights(root_counts)
            letter_weights = _inv_freq_weights(letter_counts)
            word_weights = _inv_freq_weights(word_counts)
            print(
                f"[{cfg.label_mode}] class-balanced hierarchical losses enabled "
                f"(root min/max={root_weights.min().item():.3f}/{root_weights.max().item():.3f}, "
                f"letter min/max={letter_weights.min().item():.3f}/{letter_weights.max().item():.3f}, "
                f"word min/max={word_weights.min().item():.3f}/{word_weights.max().item():.3f})"
            )

        loss_root_fn = nn.CrossEntropyLoss(weight=root_weights, label_smoothing=cfg.label_smoothing)
        loss_letter_fn = nn.CrossEntropyLoss(weight=letter_weights, label_smoothing=cfg.label_smoothing)
        loss_word_fn = nn.CrossEntropyLoss(weight=word_weights, label_smoothing=cfg.label_smoothing)

    ckpt_path, cm_csv_path, _ = _ckpt_paths(cfg)

    start_epoch = 1
    best = -1.0
    best_cm = None
    best_state = None
    best_test_at_selection = 0.0
    best_val_macro_f1 = 0.0
    best_epoch = 0
    bad_epochs = 0

    if cfg.resume and ckpt_path.exists():
        start_epoch, best, best_cm_loaded = load_checkpoint_if_available(ckpt_path, model, opt, cfg)
        if best_cm_loaded is not None:
            best_cm = best_cm_loaded
        if cfg.selection_split == "test":
            best_test_at_selection = best

    for ep in range(start_epoch, cfg.epochs + 1):
        model.train()
        total_loss = 0.0

        for x, y in train_loader:
            x, y = x.to(cfg.device), y.to(cfg.device)
            opt.zero_grad(set_to_none=True)
            if not cfg.hierarchical:
                logits = model(x)
                loss = flat_loss_fn(logits, y)
            else:
                if hierarchy is None or loss_root_fn is None or loss_letter_fn is None or loss_word_fn is None:
                    raise RuntimeError("Hierarchical train requires hierarchy + all loss functions.")
                root_logits, letter_logits, word_logits = model(x)
                loss, _ = hierarchical_batch_loss(
                    root_logits,
                    letter_logits,
                    word_logits,
                    y,
                    hierarchy,
                    loss_root_fn,
                    loss_letter_fn,
                    loss_word_fn,
                )
            loss.backward()
            opt.step()
            total_loss += loss.item() * x.size(0)

        train_loss = total_loss / max(len(train_ds), 1)
        train_acc, _, _ = evaluate(
            model,
            train_loader,
            cfg.device,
            num_classes,
            hierarchical=cfg.hierarchical,
            hierarchy=hierarchy,
            loss_fn=flat_loss_fn,
            loss_root_fn=loss_root_fn,
            loss_letter_fn=loss_letter_fn,
            loss_word_fn=loss_word_fn,
        )

        val_macro_f1 = None
        test_acc, test_loss, test_cm = None, None, None

        if cfg.selection_split == "val":
            if val_loader is None:
                raise RuntimeError("selection_split='val' requires a non-empty validation loader")
            val_acc, val_loss, val_cm = evaluate(
                model,
                val_loader,
                cfg.device,
                num_classes,
                hierarchical=cfg.hierarchical,
                hierarchy=hierarchy,
                loss_fn=flat_loss_fn,
                loss_root_fn=loss_root_fn,
                loss_letter_fn=loss_letter_fn,
                loss_word_fn=loss_word_fn,
            )
            val_macro_f1 = macro_f1_from_cm(val_cm)
            selection_acc = val_acc
        elif cfg.selection_split == "test":
            test_acc, test_loss, test_cm = evaluate(
                model,
                test_loader,
                cfg.device,
                num_classes,
                hierarchical=cfg.hierarchical,
                hierarchy=hierarchy,
                loss_fn=flat_loss_fn,
                loss_root_fn=loss_root_fn,
                loss_letter_fn=loss_letter_fn,
                loss_word_fn=loss_word_fn,
            )
            val_acc, val_loss = None, None
            selection_acc = test_acc
        else:
            # Final refit mode: train on all training data, no val/test-driven model selection.
            val_acc, val_loss = None, None
            selection_acc = train_acc

        if cfg.selection_split == "train_eval":
            improved = (ep == cfg.epochs)
        else:
            improved = selection_acc > (best + cfg.early_stopping_min_delta)

        if improved:
            if cfg.selection_split in {"val", "train_eval"}:
                test_acc, test_loss, test_cm = evaluate(
                    model,
                    test_loader,
                    cfg.device,
                    num_classes,
                    hierarchical=cfg.hierarchical,
                    hierarchy=hierarchy,
                    loss_fn=flat_loss_fn,
                    loss_root_fn=loss_root_fn,
                    loss_letter_fn=loss_letter_fn,
                    loss_word_fn=loss_word_fn,
                )

            best = selection_acc
            best_test_at_selection = float(test_acc)
            best_val_macro_f1 = float(val_macro_f1) if val_macro_f1 is not None else 0.0
            best_epoch = ep
            bad_epochs = 0
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            best_cm = test_cm.copy()

            torch.save(
                {
                    "model_state_dict": best_state,
                    "optimizer_state_dict": opt.state_dict(),
                    "epoch": ep,
                    "best_accuracy": best,
                    "best_selection_split": cfg.selection_split,
                    "best_selection_accuracy": best,
                    "best_test_accuracy_at_selection": best_test_at_selection,
                    "best_val_macro_f1": best_val_macro_f1,
                    "best_epoch": best_epoch,
                    "best_cm": best_cm.tolist(),
                    "config": cfg.__dict__,
                    "label2idx": label2idx,
                    "num_classes": num_classes,
                    "input_dim": train_ds.F,
                    "seq_len": train_ds.T,
                },
                ckpt_path,
            )
        else:
            bad_epochs += 1

        if cfg.selection_split == "val":
            print(
                f"[{cfg.label_mode}] epoch {ep:03d}/{cfg.epochs} "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.3f} val_macro_f1={val_macro_f1:.3f}"
            )
        elif cfg.selection_split == "test":
            print(
                f"[{cfg.label_mode}] epoch {ep:03d}/{cfg.epochs} "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
                f"test_loss={test_loss:.4f} test_acc={test_acc:.3f}"
            )
        else:
            print(
                f"[{cfg.label_mode}] epoch {ep:03d}/{cfg.epochs} "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
                f"mode=train_eval (final refit)"
            )

        if (
            cfg.selection_split != "train_eval"
            and cfg.early_stopping_patience is not None
            and bad_epochs >= cfg.early_stopping_patience
        ):
            print(
                f"[{cfg.label_mode}] early stopping at epoch {ep} "
                f"(no improvement for {bad_epochs} epoch(s), "
                f"min_delta={cfg.early_stopping_min_delta})"
            )
            break

    print(f"\nSaved best model to {ckpt_path}")
    if cfg.selection_split == "val":
        print(f"[{cfg.label_mode}] BEST val_acc={best:.3f} (selection split)")
        print(f"[{cfg.label_mode}] BEST val_macro_f1={best_val_macro_f1:.3f}")
        print(f"[{cfg.label_mode}] test_acc at best val epoch={best_test_at_selection:.3f}")
        print(f"[{cfg.label_mode}] best_epoch={best_epoch}")
    elif cfg.selection_split == "test":
        print(f"[{cfg.label_mode}] BEST test_acc={best:.3f}")
    else:
        print(f"[{cfg.label_mode}] FINAL refit complete on full train split")
        print(f"[{cfg.label_mode}] test_acc after final epoch={best_test_at_selection:.3f}")
        print(f"[{cfg.label_mode}] final_epoch={best_epoch}")

    # Letters vs words breakdown (combined mode only)
    if best_cm is not None and cfg.label_mode == "combined":
        letter_acc, word_acc, lc, lt, wc, wt = letters_words_accuracy(best_cm, idx2label)
        if lt > 0:
            print(f"[{cfg.label_mode}] test: letters acc={letter_acc:.3f} ({lc}/{lt})")
        if wt > 0:
            print(f"[{cfg.label_mode}] test: words  acc={word_acc:.3f} ({wc}/{wt})")

    # Confusion matrix ONLY if write_cm True
    if cfg.write_cm and best_cm is not None:
        print(f"\n[{cfg.label_mode}] Confusion Matrix (best epoch):")
        print_confusion_matrix(best_cm, idx2label, max_classes=30)
        if cfg.label_mode == "combined":
            la, wa, lc, lt, wc, wt = letters_words_accuracy(best_cm, idx2label)
            if lt or wt:
                print("\nLetters vs words (test set at best epoch):")
                if lt: print(f"  letters: acc={la:.3f}  ({lc}/{lt})")
                if wt: print(f"  words:   acc={wa:.3f}  ({wc}/{wt})")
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
    ap.add_argument("--epochs", type=int, default=None, help="Training epochs. If omitted with --use-grid, uses grid epochs.")
    ap.add_argument("--no-resume", action="store_true", help="Do NOT resume from checkpoint")
    ap.add_argument("--fresh", action="store_true", help="Force fresh start (ignores checkpoint even if compatible)")
    ap.add_argument("--use-grid", action="store_true", help="Load results/combined_best_config.json hyperparams")
    ap.add_argument(
        "--selection-split",
        choices=["test", "val", "train_eval"],
        default="val",
        help="Checkpoint selection split: val (recommended), test (legacy), or train_eval (final refit)",
    )
    ap.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Validation ratio split from train when --selection-split=val",
    )
    ap.add_argument(
        "--early-stopping-patience",
        type=int,
        default=None,
        help="Stop after N epochs with no selection metric improvement (default: disabled)",
    )
    ap.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=0.0,
        help="Minimum improvement required to reset early stopping (default: 0.0)",
    )
    ap.add_argument(
        "--class-balance",
        action="store_true",
        help="Use inverse-frequency class weights in CrossEntropyLoss.",
    )
    ap.add_argument(
        "--label-smoothing",
        type=float,
        default=0.0,
        help="Label smoothing for CrossEntropyLoss in [0, 1).",
    )
    ap.add_argument(
        "--hierarchical",
        action="store_true",
        help="Use shared-backbone hierarchical heads (root letter/word + subgroup classifier).",
    )
    args = ap.parse_args()

    if args.epochs is not None and args.epochs < 1:
        raise ValueError("--epochs must be >= 1")
    if not (0.0 <= args.label_smoothing < 1.0):
        raise ValueError("--label-smoothing must be in [0, 1)")

    cfg = TrainConfig(
        epochs=args.epochs if args.epochs is not None else TrainConfig.epochs,
        resume=not args.no_resume,
        write_cm=True,
        run_tag="",
        selection_split=args.selection_split,
        val_ratio=args.val_ratio,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
        class_balance=args.class_balance,
        label_smoothing=args.label_smoothing,
        hierarchical=args.hierarchical,
    )

    if args.use_grid:
        best = load_best_config_from_grid()
        if best is None:
            print("No results/combined_best_config.json found. Run: python grid_search.py")
        else:
            # Apply the grid-found hyperparams to this training run
            for k in [
                "rnn_type", "hidden_dim", "num_layers", "dropout",
                "lr", "batch_size", "bidirectional", "weight_decay",
                "early_stopping_patience", "early_stopping_min_delta",
            ]:
                if k in best:
                    setattr(cfg, k, best[k])

            # If not explicitly requested via CLI, restore hierarchical mode from config if present.
            if not args.hierarchical and "hierarchical" in best:
                cfg.hierarchical = bool(best["hierarchical"])

            if args.epochs is None and "epochs" in best:
                cfg.epochs = int(best["epochs"])
                print(
                    f"Using epochs={cfg.epochs} from grid config "
                    "(override with --epochs)."
                )

            print("Loaded grid best hyperparams from results/combined_best_config.json")

    if args.fresh:
        cfg.resume = False 

    train(cfg)


if __name__ == "__main__":
    main()
