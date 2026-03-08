"""
build_asl_features.py
---------------------
Reusable library for extracting MediaPipe Holistic features from an image
dataset, grouping them into fixed-size .npy files, and splitting into
train/test sets.

Public API
----------
    build_features(
        raw_dir,        # path to dataset root
        output_dir,     # where to write .npy files
        label_getter,   # fn(session, subfolder) -> str label used in filenames/paths
        image_getter,   # fn(subfolder_path) -> list[Path] sorted images in that folder
        train_ratio,    # float, default 0.8
        group_size,     # images per .npy file, default 20
        image_size,     # optional int, resize shortest side
        pose_subset,    # comma-separated landmark names
        workers,        # int or None (all cores)
        seed,           # int, default 42
    )

The caller supplies `label_getter` and `image_getter` to describe their
specific folder layout, making this module reusable across different datasets.

See run_asl_letters.py for a complete usage example.
"""

import os
import warnings

# Suppress MediaPipe / TFLite / protobuf noise — must be set before imports
os.environ["GLOG_minloglevel"]      = "3"
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"
os.environ["MEDIAPIPE_DISABLE_GPU"] = "1"
warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")

import shutil
import random
import math
import numpy as np
from pathlib import Path
from collections import defaultdict
from multiprocessing import Pool
from typing import Callable

import cv2
import mediapipe as mp
from extract_asl_features import (
    parse_pose_subset, resize_image, extract_landmark_coords,
    get_anchor_and_scale, normalize_coords,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

DEFAULT_TRAIN_RATIO = 0.8
DEFAULT_GROUP_SIZE  = 20
DEFAULT_POSE_SUBSET = (
    "LEFT_SHOULDER,RIGHT_SHOULDER,LEFT_ELBOW,RIGHT_ELBOW,LEFT_WRIST,RIGHT_WRIST"
)

# ---------------------------------------------------------------------------
# Per-worker MediaPipe session (initialized once per worker process)
# ---------------------------------------------------------------------------
_holistic   = None
_pose_idxs  = None
_image_size = None


def _worker_init(pose_subset: str, image_size):
    global _holistic, _pose_idxs, _image_size
    import sys
    sys.stderr = open(os.devnull, "w")  # silence abseil C++ stderr in workers
    _pose_idxs  = parse_pose_subset(pose_subset)
    _image_size = image_size
    _holistic   = mp.solutions.holistic.Holistic(
        static_image_mode=True,
        model_complexity=2,
        enable_segmentation=False,
        refine_face_landmarks=False,
    )


def _process_group(task):
    """Worker: extract features for one group of images → save (group_size, D) .npy."""
    image_paths, out_path_str = task
    out_path = Path(out_path_str)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    vectors = []
    for p in image_paths:
        img_bgr   = cv2.imread(p)
        image_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        if _image_size is not None:
            image_rgb = resize_image(image_rgb, _image_size)

        results = _holistic.process(image_rgb)

        left_hand_coords  = extract_landmark_coords(results.left_hand_landmarks)
        right_hand_coords = extract_landmark_coords(results.right_hand_landmarks)
        pose_coords_full  = extract_landmark_coords(results.pose_landmarks)
        anchor, scale     = get_anchor_and_scale(results.pose_landmarks)

        pose_coords = pose_coords_full[_pose_idxs] if pose_coords_full is not None else None

        left_hand_norm  = normalize_coords(left_hand_coords,  anchor, scale) if left_hand_coords  is not None else None
        right_hand_norm = normalize_coords(right_hand_coords, anchor, scale) if right_hand_coords is not None else None
        pose_norm       = normalize_coords(pose_coords,       anchor, scale) if pose_coords       is not None else None

        lp = 1 if left_hand_norm  is not None else 0
        rp = 1 if right_hand_norm is not None else 0
        pp = 1 if pose_norm       is not None else 0

        if left_hand_norm  is None: left_hand_norm  = np.zeros((21, 3), dtype=np.float32)
        if right_hand_norm is None: right_hand_norm = np.zeros((21, 3), dtype=np.float32)
        if pose_norm       is None: pose_norm       = np.zeros((len(_pose_idxs), 3), dtype=np.float32)

        presence = np.array([lp, rp, pp], dtype=np.float32)
        vec = np.concatenate([left_hand_norm.flatten(), right_hand_norm.flatten(),
                              pose_norm.flatten(), presence])
        vectors.append(vec)

    np.save(out_path_str, np.stack(vectors, axis=0))
    return out_path_str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_groups(image_paths: list, group_size: int) -> list:
    """Split a flat list of paths into sequential groups of group_size."""
    n = (len(image_paths) // group_size) * group_size
    paths = image_paths[:n]
    return [paths[i : i + group_size] for i in range(0, n, group_size)]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_features(
    raw_dir:      str,
    output_dir:   str,
    label_getter: Callable[[str, Path], str],
    image_getter: Callable[[Path], list],
    train_ratio:  float = DEFAULT_TRAIN_RATIO,
    group_size:   int   = DEFAULT_GROUP_SIZE,
    image_size:   int   = None,
    pose_subset:  str   = DEFAULT_POSE_SUBSET,
    workers:      int   = 1,
    seed:         int   = 42,
    naming_style: str   = "default",
):
    """
    Extract features from a dataset and write grouped .npy files.

    Parameters
    ----------
    raw_dir : str
        Root directory of the raw dataset.
    output_dir : str
        Where to write output. Cleared on each run.
    label_getter : Callable[[str, Path], str]
        Called as label_getter(session_name, subfolder_path) → label string.
        Used as the subdirectory name under train/test and in the filename.
    image_getter : Callable[[Path], list[Path]]
        Called as image_getter(subfolder_path) → sorted list of image Paths.
    train_ratio : float
        Fraction of groups per label used for training (default 0.8).
    group_size : int
        Number of images per output .npy file (default 20).
    image_size : int or None
        If set, resize shortest side to this many pixels before extraction.
    pose_subset : str
        Comma-separated MediaPipe pose landmark names.
    workers : int or None
        Worker processes. None = all CPU cores.
    seed : int
        Random seed for reproducible train/test split.
    naming_style : str
        Naming convention for output files. Options:
        - "default": letter_A_1_train.npy (original format)
        - "video": letter_a1_training.npy (video pipeline format)
        - "word": word_brother1_training.npy (word-level signs)
    """
    raw_dir_p    = Path(raw_dir).resolve()
    output_dir_p = Path(output_dir).resolve()

    if not raw_dir_p.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_dir_p}")

    # Always start fresh
    if output_dir_p.exists():
        print(f"Clearing existing output directory {output_dir_p} …")
        shutil.rmtree(output_dir_p)
    output_dir_p.mkdir(parents=True, exist_ok=True)

    # Check if raw data is pre-split (has train/test subdirectories)
    train_dir = raw_dir_p / "train"
    test_dir = raw_dir_p / "test"
    is_presplit = train_dir.is_dir() and test_dir.is_dir()

    if is_presplit:
        print(f"Detected pre-split data in {raw_dir_p}")
        print(f"Processing train/ and test/ separately…")
        
        # Process train and test separately
        train_label_images = defaultdict(list)
        test_label_images = defaultdict(list)
        
        for split_name, split_dir, split_dict in [("train", train_dir, train_label_images), 
                                                    ("test", test_dir, test_label_images)]:
            print(f"\nScanning {split_name}/ …")
            for label_dir in sorted(split_dir.iterdir()):
                if not label_dir.is_dir():
                    continue
                for subfolder in sorted(label_dir.iterdir()):
                    if not subfolder.is_dir():
                        continue
                    label = label_getter(split_name, subfolder)
                    images = image_getter(subfolder)
                    if images:
                        split_dict[label].extend(images)
        
        # Build groups for pre-split data
        train_jobs = []
        test_jobs = []
        
        all_labels = sorted(set(train_label_images.keys()) | set(test_label_images.keys()))
        print(f"\nFound {len(all_labels)} labels: {', '.join(all_labels)}")
        
        for label in all_labels:
            if label in train_label_images:
                groups = _make_groups(train_label_images[label], group_size)
                print(f"  {label} (train): {len(train_label_images[label])} images → {len(groups)} groups")
                for gi, group in enumerate(groups):
                    train_jobs.append((label, gi, group))
            
            if label in test_label_images:
                groups = _make_groups(test_label_images[label], group_size)
                print(f"  {label} (test): {len(test_label_images[label])} images → {len(groups)} groups")
                for gi, group in enumerate(groups):
                    test_jobs.append((label, gi, group))
        
        print(f"\nPre-split preserved: {len(train_jobs)} train groups, {len(test_jobs)} test groups")
        labels = all_labels
        
    else:
        # Legacy behavior: scan and split during feature extraction
        print(f"Scanning {raw_dir_p} …")
        label_images: dict[str, list] = defaultdict(list)

        for session_dir in sorted(raw_dir_p.iterdir()):
            if not session_dir.is_dir():
                continue
            for subfolder in sorted(session_dir.iterdir()):
                if not subfolder.is_dir():
                    continue
                label  = label_getter(session_dir.name, subfolder)
                images = image_getter(subfolder)
                if images:
                    label_images[label].extend(images)

        if not label_images:
            raise ValueError("No images discovered. Check raw_dir and your label/image getters.")

        labels = sorted(label_images.keys())
        print(f"Found {len(labels)} labels: {', '.join(labels)}")

        # Build groups
        all_jobs = []
        for label in labels:
            groups = _make_groups(label_images[label], group_size)
            print(f"  {label}: {len(label_images[label])} images → {len(groups)} groups")
            for gi, group in enumerate(groups):
                all_jobs.append((label, gi, group))

        # Deterministic per-label shuffle then split
        rng = random.Random(seed)
        by_label = defaultdict(list)
        for job in all_jobs:
            by_label[job[0]].append(job)

        train_jobs, test_jobs = [], []
        for label in labels:
            jobs = by_label[label]
            rng.shuffle(jobs)

            n_total = len(jobs)
            n_train = int(math.floor(n_total * train_ratio))

            # Keep at least one sample in both splits when a class has 2+ groups.
            if n_total >= 2:
                n_train = min(max(n_train, 1), n_total - 1)
            else:
                n_train = n_total

            train_jobs.extend(jobs[:n_train])
            test_jobs.extend(jobs[n_train:])

        print(f"\nSplit: {len(train_jobs)} train groups, {len(test_jobs)} test groups "
              f"(ratio={train_ratio})")

    def assign_filenames(jobs, split_tag):
        counter = {}
        result  = []
        for label, _gi, paths in jobs:
            n = counter.get(label, 1)
            counter[label] = n + 1
            
            # Apply naming convention based on naming_style
            if naming_style == "video":
                # Video format: letter_a1_training.npy
                split_word = "training" if split_tag == "train" else "testing"
                fname = f"letter_{label.lower()}{n}_{split_word}.npy"
            elif naming_style == "word":
                # Word format: word_brother1_training.npy
                split_word = "training" if split_tag == "train" else "testing"
                fname = f"word_{label.lower()}{n}_{split_word}.npy"
            else:
                # Default format: letter_A_1_train.npy
                fname = f"letter_{label}_{n}_{split_tag}.npy"
            
            out_path = output_dir_p / split_tag / label / fname
            result.append((label, paths, out_path))
        return result

    train_tasks = assign_filenames(train_jobs, "train")
    test_tasks  = assign_filenames(test_jobs,  "test")
    all_tasks   = train_tasks + test_tasks

    worker_tasks = [
        ([str(p) for p in paths], str(out_path))
        for _, paths, out_path in all_tasks
    ]

    total = len(worker_tasks)
    print(f"\nExtracting features using {workers or 'all'} worker(s) …")

    with Pool(
        processes=workers,
        initializer=_worker_init,
        initargs=(pose_subset, image_size),
    ) as pool:
        for i, out_path_str in enumerate(pool.imap(_process_group, worker_tasks)):
            if (i + 1) % 10 == 0 or i == 0 or i == total - 1:
                rel = Path(out_path_str).relative_to(output_dir_p)
                print(f"  [{i+1}/{total}] {rel}")

    print(f"\nDone. Features written to {output_dir_p}")
    print(f"  Train: {len(train_tasks)} files")
    print(f"  Test:  {len(test_tasks)} files")
