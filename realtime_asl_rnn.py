#!/usr/bin/env python3
"""
realtime_asl_rnn.py (cleaned)

- Opens webcam
- Every 0.1s extracts MediaPipe Holistic features (same layout as training)
- Maintains a rolling buffer of length T (sequence length from checkpoint)
- Runs the trained RNN and overlays predicted label + confidence
"""

import time
from collections import deque
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import mediapipe as mp

# Import your training-time model code
from train_rnn import (
    RNNClassifier,
    HierarchicalRNNClassifier,
    build_hierarchy_map,
    hierarchical_global_logits,
)

# -----------------------------
# Pose landmark indices (same as your extractor)
# -----------------------------
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
NOSE = 0

POSE_LANDMARK_NAMES = {
    "LEFT_SHOULDER": LEFT_SHOULDER,
    "RIGHT_SHOULDER": RIGHT_SHOULDER,
    "LEFT_ELBOW": LEFT_ELBOW,
    "RIGHT_ELBOW": RIGHT_ELBOW,
    "LEFT_WRIST": LEFT_WRIST,
    "RIGHT_WRIST": RIGHT_WRIST,
}


def parse_pose_subset(subset_str: str) -> List[int]:
    names = [s.strip().upper() for s in subset_str.split(",")]
    indices = []
    for name in names:
        if name not in POSE_LANDMARK_NAMES:
            raise ValueError(f"Unknown pose landmark: {name}")
        indices.append(POSE_LANDMARK_NAMES[name])
    return indices


def extract_landmark_coords(landmarks) -> Optional[np.ndarray]:
    if landmarks is None:
        return None
    coords = [[lm.x, lm.y, lm.z] for lm in landmarks.landmark]
    return np.array(coords, dtype=np.float32)


def get_anchor_and_scale(pose_landmarks) -> Tuple[np.ndarray, float]:
    if pose_landmarks is None:
        return np.array([0.0, 0.0, 0.0], dtype=np.float32), 1.0

    lms = pose_landmarks.landmark
    ls = lms[LEFT_SHOULDER]
    rs = lms[RIGHT_SHOULDER]

    # shoulders visible → anchor midpoint, scale shoulder distance
    if (ls.visibility > 0.5) and (rs.visibility > 0.5):
        anchor = np.array(
            [(ls.x + rs.x) / 2, (ls.y + rs.y) / 2, (ls.z + rs.z) / 2],
            dtype=np.float32,
        )
        scale = float(np.sqrt((ls.x - rs.x) ** 2 + (ls.y - rs.y) ** 2 + (ls.z - rs.z) ** 2))
        return anchor, scale

    # fallback: nose visible
    nose = lms[NOSE]
    if nose.visibility > 0.5:
        return np.array([nose.x, nose.y, nose.z], dtype=np.float32), 1.0

    return np.array([0.0, 0.0, 0.0], dtype=np.float32), 1.0


def normalize_coords(coords: Optional[np.ndarray], anchor: np.ndarray, scale: float) -> Optional[np.ndarray]:
    if coords is None:
        return None
    return (coords - anchor) / max(scale, 1e-6)


# -----------------------------
# Real-time feature extraction (matches your extractor output layout)
# -----------------------------
def extract_features_from_frame_rgb(frame_rgb: np.ndarray, holistic, pose_subset: str) -> np.ndarray:
    """
    Returns the same feature vector format as extract_asl_features.py:
      left hand (21*3) + right hand (21*3) + pose subset (len*3) + presence flags (3)
    """
    pose_indices = parse_pose_subset(pose_subset)

    results = holistic.process(frame_rgb)

    left_hand_coords = extract_landmark_coords(results.left_hand_landmarks)
    right_hand_coords = extract_landmark_coords(results.right_hand_landmarks)
    pose_coords_full = extract_landmark_coords(results.pose_landmarks)

    anchor, scale = get_anchor_and_scale(results.pose_landmarks)

    pose_coords = pose_coords_full[pose_indices] if pose_coords_full is not None else None

    left_hand_norm = normalize_coords(left_hand_coords, anchor, scale) if left_hand_coords is not None else None
    right_hand_norm = normalize_coords(right_hand_coords, anchor, scale) if right_hand_coords is not None else None
    pose_norm = normalize_coords(pose_coords, anchor, scale) if pose_coords is not None else None

    left_present = 1.0 if left_hand_norm is not None else 0.0
    right_present = 1.0 if right_hand_norm is not None else 0.0
    pose_present = 1.0 if pose_norm is not None else 0.0

    if left_hand_norm is None:
        left_hand_norm = np.zeros((21, 3), dtype=np.float32)
    if right_hand_norm is None:
        right_hand_norm = np.zeros((21, 3), dtype=np.float32)
    if pose_norm is None:
        pose_norm = np.zeros((len(pose_indices), 3), dtype=np.float32)

    feat = np.concatenate(
        [
            left_hand_norm.flatten(),
            right_hand_norm.flatten(),
            pose_norm.flatten(),
            np.array([left_present, right_present, pose_present], dtype=np.float32),
        ],
        axis=0,
    ).astype(np.float32)

    return feat


# -----------------------------
# Load checkpointed model (CLEAN)
# -----------------------------
def load_model(ckpt_path: str, device: str):
    ckpt = torch.load(ckpt_path, map_location=device)

    cfg = ckpt.get("config", {})
    num_classes = int(ckpt["num_classes"])
    input_dim = int(ckpt["input_dim"])
    seq_len = int(ckpt["seq_len"])

    label2idx = ckpt["label2idx"]
    idx2label = {v: k for k, v in label2idx.items()}

    # Debug prints so you can verify words are in the label map
    print("Loaded classes:", len(label2idx))
    print("Example labels:", list(label2idx.keys())[:25])
    print("Has words?      ", any(k.startswith("word_") for k in label2idx))
    print("Has letter_all? ", "letter_all" in label2idx)

    hierarchical = bool(cfg.get("hierarchical", False))

    if hierarchical:
        hierarchy = build_hierarchy_map(idx2label)
        model = HierarchicalRNNClassifier(
            input_dim=input_dim,
            hidden_dim=int(cfg["hidden_dim"]),
            num_layers=int(cfg["num_layers"]),
            rnn_type=str(cfg["rnn_type"]),
            dropout=float(cfg["dropout"]),
            num_letter_classes=len(hierarchy.letter_indices),
            num_word_classes=len(hierarchy.word_indices),
            bidirectional=bool(cfg["bidirectional"]),
        ).to(device)
    else:
        hierarchy = None
        model = RNNClassifier(
            input_dim=input_dim,
            hidden_dim=int(cfg["hidden_dim"]),
            num_layers=int(cfg["num_layers"]),
            rnn_type=str(cfg["rnn_type"]),
            dropout=float(cfg["dropout"]),
            num_classes=num_classes,
            bidirectional=bool(cfg["bidirectional"]),
        ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, hierarchical, hierarchy, idx2label, seq_len, input_dim


def main():
    # ---- Settings ----
    CKPT = "models/combined_rnn_best.pt"
    CAM_INDEX = 0
    SAMPLE_PERIOD = 0.1  # seconds (10 Hz)
    POSE_SUBSET = "LEFT_SHOULDER,RIGHT_SHOULDER,LEFT_ELBOW,RIGHT_ELBOW,LEFT_WRIST,RIGHT_WRIST"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, hierarchical, hierarchy, idx2label, T, F = load_model(CKPT, device)

    print(f"\nLoaded: {CKPT}")
    print(f"Expected: T={T}, F={F}, hierarchical={hierarchical}, device={device}\n")

    # rolling buffer of last T feature vectors
    buf = deque(maxlen=T)

    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera. Try CAM_INDEX=1 or 2.")

    mp_holistic = mp.solutions.holistic

    with mp_holistic.Holistic(
        static_image_mode=False,  # video mode
        model_complexity=2,
        enable_segmentation=False,
        refine_face_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:

        last_sample = 0.0
        pred_label = "..."
        pred_conf = 0.0

        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            now = time.time()

            # Sample at ~10 Hz
            if now - last_sample >= SAMPLE_PERIOD:
                last_sample = now

                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                feat = extract_features_from_frame_rgb(frame_rgb, holistic, POSE_SUBSET)

                # Sanity check: feature length must match model input dim
                if feat.shape[0] != F:
                    raise RuntimeError(
                        f"Feature dim mismatch: got {feat.shape[0]}, expected {F}. "
                        f"Check POSE_SUBSET matches training."
                    )

                buf.append(feat)

                # Build (1, T, F) sequence, pad with zeros until buffer fills
                seq = np.stack(list(buf), axis=0)  # (len_buf, F)
                if seq.shape[0] < T:
                    pad = np.zeros((T - seq.shape[0], F), dtype=np.float32)
                    seq = np.vstack([pad, seq])

                x = torch.from_numpy(seq[None, :, :]).to(device)  # (1, T, F)

                with torch.no_grad():
                    if not hierarchical:
                        logits = model(x)
                    else:
                        root_logits, letter_logits, word_logits = model(x)
                        logits = hierarchical_global_logits(root_logits, letter_logits, word_logits, hierarchy)

                    probs = torch.softmax(logits, dim=1)
                    conf, idx = torch.max(probs, dim=1)
                    pred_conf = float(conf.item())
                    pred_label = idx2label[int(idx.item())]

            # Overlay
            overlay = frame_bgr
            cv2.putText(
                overlay, f"Pred: {pred_label}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2
            )
            cv2.putText(
                overlay, f"Conf: {pred_conf:.2f}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2
            )
            cv2.putText(
                overlay, "Press Q to quit", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
            )

            cv2.imshow("ASL RNN Live", overlay)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q")):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()