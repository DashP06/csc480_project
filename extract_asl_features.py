#!/usr/bin/env python3
import argparse
import numpy as np
import cv2
import mediapipe as mp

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


def main():
    parser = argparse.ArgumentParser(description='Extract ASL positional features from a single image')
    parser.add_argument('--input', required=True, help='Path to input RGB image')
    parser.add_argument('--output', required=True, help='Path to output .npy file')
    parser.add_argument('--image_size', type=int, default=None,
                        help='Resize image so shortest side equals this value (preserves aspect ratio)')
    parser.add_argument('--pose_subset', type=str,
                        default='LEFT_SHOULDER,RIGHT_SHOULDER,LEFT_ELBOW,RIGHT_ELBOW,LEFT_WRIST,RIGHT_WRIST',
                        help='Comma-separated pose landmark names')
    
    args = parser.parse_args()
    
    # Extract features
    feature_vector = extract_features(args.input, image_size=args.image_size, pose_subset=args.pose_subset)
    
    # Save to .npy file
    np.save(args.output, feature_vector)
    
    # Print success message
    print(f"Extracted D={len(feature_vector)} features from {args.input} → {args.output}")


if __name__ == '__main__':
    main()
