#!/usr/bin/env python3
"""
ASL Feature Extractor — Extract positional features from images for sign-language recognition.

WHAT IT DOES
------------
This script uses MediaPipe Holistic to detect pose and hand landmarks in images (e.g. ASL
signs) and outputs a fixed-size numerical feature vector per image. The features are:

  • Left hand: 21 landmarks × 3 (x, y, z) = 63 values, normalized relative to the body.
  • Right hand: 21 landmarks × 3 = 63 values, same normalization.
  • Pose subset: by default 6 landmarks (left/right shoulder, elbow, wrist) × 3 = 18 values.
  • Presence flags: 3 values (left hand present, right hand present, pose present) as 0 or 1.

Normalization uses the midpoint of the two shoulders as anchor and shoulder-to-shoulder
distance as scale, so the same sign at different distances or positions yields comparable
vectors. If a hand or pose is not detected, that part is filled with zeros and the
corresponding presence flag is 0. Total feature dimension D is fixed (e.g. 63+63+18+3=147
with the default pose subset).

INPUT
-----
  • Single image: A file path (string) to an image (e.g. .jpg, .png), or a numpy array in
    RGB shape (H, W, 3). For arrays, the image must be RGB; BGR (e.g. raw cv2.imread
    output) will give wrong colors and worse detection.
  • Directory: A folder path containing images in any structure (e.g. asl_dataset_TIMESTAMP/
    with subfolders A/, B/, ...). All files with extensions .jpg, .jpeg, .png, .bmp are
    processed. This matches the layout produced by auto_asl_dataset.py.

OUTPUT
------
  • Single image: One .npy file containing a 1D numpy array of shape (D,) and dtype
    float (float32 for zeros/presence, float64 for coordinates unless you cast).
  • Directory: One .npy file per image, written under the given output directory with the
    same relative path as the input but with .npy extension (e.g. A/leon_A_0000.jpg →
    A/leon_A_0000.npy). You can load with np.load("path/to/file.npy").

HOW TO USE
----------
  Command line — single image:

    python extract_asl_features.py --input path/to/image.jpg --output path/to/features.npy

  Command line — entire dataset (e.g. after collecting with auto_asl_dataset.py):

    python extract_asl_features.py --input_dir asl_dataset_20250218_123456 --output_dir asl_dataset_20250218_123456_features

  Optional flags:

    --image_size N     Resize so the shortest side is N pixels (keeps aspect ratio).
    --pose_subset S    Comma-separated pose landmark names, e.g.
                       LEFT_SHOULDER,RIGHT_SHOULDER,LEFT_ELBOW,RIGHT_ELBOW,LEFT_WRIST,RIGHT_WRIST

  Python API:

    from extract_asl_features import extract_features, extract_features_from_directory

    # One image (path or RGB array)
    vec = extract_features("photo.jpg")
    vec = extract_features(rgb_array, image_size=256)
    np.save("out.npy", vec)

    # Whole directory
    extract_features_from_directory("asl_dataset_20250218_123456", "features_output")
"""
import argparse
import os
import numpy as np
import cv2
import mediapipe as mp
from multiprocessing import Pool
from functools import partial

# MediaPipe landmark indices
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
NOSE = 0

POSE_LANDMARK_NAMES = {
    'LEFT_SHOULDER': LEFT_SHOULDER,
    'RIGHT_SHOULDER': RIGHT_SHOULDER,
    'LEFT_ELBOW': LEFT_ELBOW,
    'RIGHT_ELBOW': RIGHT_ELBOW,
    'LEFT_WRIST': LEFT_WRIST,
    'RIGHT_WRIST': RIGHT_WRIST,
}


def parse_pose_subset(subset_str):
    """Parse comma-separated pose landmark names."""
    names = [s.strip().upper() for s in subset_str.split(',')]
    indices = []
    for name in names:
        if name in POSE_LANDMARK_NAMES:
            indices.append(POSE_LANDMARK_NAMES[name])
        else:
            raise ValueError(f"Unknown pose landmark: {name}")
    return indices


def resize_image(image, target_size):
    """Resize image so shortest side equals target_size, preserving aspect ratio."""
    h, w = image.shape[:2]
    if h <= w:
        new_h = target_size
        new_w = int(w * target_size / h)
    else:
        new_w = target_size
        new_h = int(h * target_size / w)
    return cv2.resize(image, (new_w, new_h))


def extract_landmark_coords(landmarks):
    """Extract (x, y, z) coordinates from MediaPipe landmarks."""
    if landmarks is None:
        return None
    coords = []
    for landmark in landmarks.landmark:
        coords.append([landmark.x, landmark.y, landmark.z])
    return np.array(coords)


def normalize_coords(coords, anchor, scale):
    """Normalize coordinates: (coords - anchor) / max(scale, 1e-6)."""
    if coords is None:
        return None
    normalized = (coords - anchor) / max(scale, 1e-6)
    return normalized


def get_anchor_and_scale(pose_landmarks):
    """Compute anchor point and scale from pose landmarks."""
    if pose_landmarks is None:
        return np.array([0.0, 0.0, 0.0]), 1.0
    
    landmarks = pose_landmarks.landmark
    
    # Try shoulders first
    left_shoulder = landmarks[LEFT_SHOULDER]
    right_shoulder = landmarks[RIGHT_SHOULDER]
    
    if (left_shoulder.visibility > 0.5 and right_shoulder.visibility > 0.5):
        anchor = np.array([
            (left_shoulder.x + right_shoulder.x) / 2,
            (left_shoulder.y + right_shoulder.y) / 2,
            (left_shoulder.z + right_shoulder.z) / 2
        ])
        scale = np.sqrt(
            (left_shoulder.x - right_shoulder.x) ** 2 +
            (left_shoulder.y - right_shoulder.y) ** 2 +
            (left_shoulder.z - right_shoulder.z) ** 2
        )
        return anchor, scale
    
    # Fall back to nose
    nose = landmarks[NOSE]
    if nose.visibility > 0.5:
        anchor = np.array([nose.x, nose.y, nose.z])
        return anchor, 1.0
    
    # Default
    return np.array([0.0, 0.0, 0.0]), 1.0


def extract_features(image, image_size=None, pose_subset='LEFT_SHOULDER,RIGHT_SHOULDER,LEFT_ELBOW,RIGHT_ELBOW,LEFT_WRIST,RIGHT_WRIST'):
    """
    Extract ASL positional features from an image.
    
    Args:
        image: Input image as numpy array (RGB format) or file path (str)
        image_size: Optional int to resize image so shortest side equals this value
        pose_subset: Comma-separated pose landmark names (default: standard 6 landmarks)
    
    Returns:
        numpy.ndarray: Feature vector of shape [D]
    """
    # Load image if path provided
    if isinstance(image, str):
        img = cv2.imread(image)
        if img is None:
            raise ValueError(f"Could not read image from {image}")
        image_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        # Assume image is already RGB numpy array
        image_rgb = image.copy()
    
    # Resize if requested
    if image_size is not None:
        image_rgb = resize_image(image_rgb, image_size)
    
    # Parse pose subset
    pose_indices = parse_pose_subset(pose_subset)
    
    # Initialize MediaPipe Holistic
    mp_holistic = mp.solutions.holistic
    with mp_holistic.Holistic(
        static_image_mode=True,
        model_complexity=2,
        enable_segmentation=False,
        refine_face_landmarks=False
    ) as holistic:
        # Process image
        results = holistic.process(image_rgb)
        
        # Extract landmark coordinates
        left_hand_coords = extract_landmark_coords(results.left_hand_landmarks)
        right_hand_coords = extract_landmark_coords(results.right_hand_landmarks)
        pose_coords_full = extract_landmark_coords(results.pose_landmarks)
        
        # Get anchor and scale for normalization
        anchor, scale = get_anchor_and_scale(results.pose_landmarks)
        
        # Extract pose subset
        pose_coords = None
        if pose_coords_full is not None:
            pose_coords = pose_coords_full[pose_indices]
        
        # Normalize coordinates
        left_hand_norm = normalize_coords(left_hand_coords, anchor, scale) if left_hand_coords is not None else None
        right_hand_norm = normalize_coords(right_hand_coords, anchor, scale) if right_hand_coords is not None else None
        pose_norm = normalize_coords(pose_coords, anchor, scale) if pose_coords is not None else None
        
        # Build presence masks
        left_hand_present = 1 if left_hand_norm is not None else 0
        right_hand_present = 1 if right_hand_norm is not None else 0
        pose_present = 1 if pose_norm is not None else 0
        
        # Fill missing landmarks with zeros
        if left_hand_norm is None:
            left_hand_norm = np.zeros((21, 3), dtype=np.float32)
        if right_hand_norm is None:
            right_hand_norm = np.zeros((21, 3), dtype=np.float32)
        if pose_norm is None:
            pose_norm = np.zeros((len(pose_indices), 3), dtype=np.float32)
        
        # Flatten and concatenate
        left_hand_flat = left_hand_norm.flatten()
        right_hand_flat = right_hand_norm.flatten()
        pose_flat = pose_norm.flatten()
        presence_masks = np.array([left_hand_present, right_hand_present, pose_present], dtype=np.float32)
        
        feature_vector = np.concatenate([left_hand_flat, right_hand_flat, pose_flat, presence_masks])
        
        return feature_vector


# Image extensions to discover when using --input_dir
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp'}


def _process_one(img_path, input_dir, output_dir, image_size, pose_subset):
    rel = os.path.relpath(img_path, input_dir)
    base, _ = os.path.splitext(rel)
    out_path = os.path.join(output_dir, base + '.npy')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    feature_vector = extract_features(img_path, image_size=image_size, pose_subset=pose_subset)
    np.save(out_path, feature_vector)
    return rel


def extract_features_from_directory(input_dir, output_dir, image_size=None, pose_subset=None):
    input_dir = os.path.abspath(input_dir)
    output_dir = os.path.abspath(output_dir)
    if pose_subset is None:
        pose_subset = 'LEFT_SHOULDER,RIGHT_SHOULDER,LEFT_ELBOW,RIGHT_ELBOW,LEFT_WRIST,RIGHT_WRIST'

    image_paths = []
    for root, _dirs, files in os.walk(input_dir):
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext in IMAGE_EXTENSIONS:
                image_paths.append(os.path.join(root, f))

    if not image_paths:
        raise ValueError(f"No images found under {input_dir}")

    os.makedirs(output_dir, exist_ok=True)

    worker = partial(_process_one, input_dir=input_dir, output_dir=output_dir,
                     image_size=image_size, pose_subset=pose_subset)

    total = len(image_paths)
    with Pool() as pool:  # Pool() with no args uses all CPU cores
        for i, rel in enumerate(pool.imap(worker, sorted(image_paths))):
            if (i + 1) % 100 == 0 or i == 0 or i == total - 1:
                print(f"  [{i + 1}/{total}] {rel}")

    print(f"Extracted features for {total} images → {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='Extract ASL positional features from image(s). '
        'Use either a single image (--input/--output) or a directory (--input_dir/--output_dir).'
    )
    parser.add_argument('--input', help='Path to a single input image')
    parser.add_argument('--output', help='Path to output .npy file (single image mode)')
    parser.add_argument('--input_dir', help='Path to dataset root (e.g. asl_dataset_TIMESTAMP); processes all images')
    parser.add_argument('--output_dir', help='Path to output directory for .npy files (mirrors input_dir structure)')
    parser.add_argument('--image_size', type=int, default=None,
                        help='Resize image so shortest side equals this value (preserves aspect ratio)')
    parser.add_argument('--pose_subset', type=str,
                        default='LEFT_SHOULDER,RIGHT_SHOULDER,LEFT_ELBOW,RIGHT_ELBOW,LEFT_WRIST,RIGHT_WRIST',
                        help='Comma-separated pose landmark names')
    
    args = parser.parse_args()
    
    single = args.input is not None and args.output is not None
    batch = args.input_dir is not None and args.output_dir is not None
    if single and batch:
        parser.error("Use either (--input and --output) or (--input_dir and --output_dir), not both.")
    if not single and not batch:
        parser.error("Provide either --input and --output, or --input_dir and --output_dir.")
    
    if batch:
        print(f"Processing directory: {args.input_dir} → {args.output_dir}")
        extract_features_from_directory(
            args.input_dir, args.output_dir,
            image_size=args.image_size, pose_subset=args.pose_subset
        )
        return

    # Single image mode
    feature_vector = extract_features(args.input, image_size=args.image_size, pose_subset=args.pose_subset)
    np.save(args.output, feature_vector)
    print(f"Extracted D={len(feature_vector)} features from {args.input} → {args.output}")


if __name__ == '__main__':
    main()
