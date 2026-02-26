#!/usr/bin/env python3

'''
Run this file to build ASL word features from video-extracted frames.

This script processes video-extracted frames for word-level signs (like "brother", "call", etc.)
and creates trajectory-based training datasets with the naming convention: 
word_brother1_training, word_call2_testing, etc.

Output follows the trajectory format:
- Each .npy file contains exactly 20 frames (one trajectory)
- Files are organized into train/test folders
- Naming: word_{word}{number}_{training|testing}.npy
'''

from pathlib import Path
from build_asl_features import build_features, IMAGE_EXTENSIONS

def label_getter(session_name, subfolder):
    """Get label from subfolder name (word_brother, word_call, etc.)"""
    name = subfolder.name.lower()
    # Remove 'word_' prefix if present
    if name.startswith('word_'):
        return name[5:]  # Remove 'word_' prefix
    return name

def image_getter(subfolder):
    """Get all images from all video subfolders, sorted chronologically"""
    # Recursively find all jpg files in all video subfolders
    return sorted(subfolder.rglob('*.jpg'))

if __name__ == "__main__":
    build_features(
        # Source folder (video-extracted frames) and destination folder
        raw_dir      = "data/raw/asl_letters",
        output_dir   = "data/features/asl_words",
        label_getter = label_getter,
        image_getter = image_getter,
        # Video extraction already provides 20 frames per video,
        # so group_size=20 creates one trajectory per video
        group_size   = 20,
        # Use word naming convention: word_brother1_training.npy
        naming_style = "word",
    )
