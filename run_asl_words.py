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
    """Get label from parent folder name (word_brother, word_call, etc.)
    
    For pre-split data: subfolder = .../train/word_brother/brother_07932
    For legacy data: subfolder = .../session_name/word_brother
    """
    # Check if parent is a label folder (starts with 'word_')
    parent_name = subfolder.parent.name.lower()
    if parent_name.startswith('word_'):
        # Pre-split structure: use parent folder name
        return parent_name[5:]  # Remove 'word_' prefix
    
    # Legacy structure: use subfolder name
    name = subfolder.name.lower()
    if name.startswith('word_'):
        return name[5:]
    return name

def image_getter(subfolder):
    """Get all images from all video subfolders, sorted chronologically"""
    # Recursively find all jpg files in all video subfolders
    return sorted(p for p in subfolder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)

if __name__ == "__main__":
    build_features(
        # Source folder (video-extracted frames) and destination folder
        raw_dir      = "data/raw/asl_words",
        output_dir   = "data/features/asl_words",
        label_getter = label_getter,
        image_getter = image_getter,
        # Video extraction already provides 20 frames per video,
        # so group_size=20 creates one trajectory per video
        group_size   = 20,
        # Use word naming convention: word_brother1_training.npy
        naming_style = "word",
        workers=1,
    )
