#!/usr/bin/env python3

'''
Run this file to build asl letter features from asl letter raws
'''

from pathlib import Path
from build_asl_features import build_features, IMAGE_EXTENSIONS

def label_getter(session_name, subfolder):
    """Get letter label for both pre-split and legacy layouts.
    
    For legacy data: session_name like 'ashley_20260224_150141', subfolder like 'A'
    For pre-split data: session_name like 'train', subfolder parent like 'A'
    """
    # Check if this is pre-split data (session_name is 'train' or 'test')
    if session_name in ('train', 'test'):
        # Pre-split: use parent folder name
        parent_name = subfolder.parent.name
        return parent_name.upper()
    
    # Legacy structure: subfolder itself is the letter folder.
    name = subfolder.name.lower()
    if name.startswith('letter_'):
        return name[7:].upper()  # Remove 'letter_' prefix and uppercase
    return name.upper()

def image_getter(subfolder):
    """Get all images, including from video subfolders if they exist"""
    # Try to find images recursively first (for per-video structure)
    images = list(subfolder.rglob('*.jpg'))
    if images:
        return sorted(images)
    # Fallback for flat structure
    return sorted(p for p in subfolder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


if __name__ == "__main__":
    build_features(
        # Source folder and destination folder
        raw_dir      = "data/raw/asl_letters",
        output_dir   = "data/features/asl_letters",
        label_getter = label_getter,
        image_getter = image_getter,
        # Use 20 images per group for consistency with video pipeline
        group_size   = 20,
        # Use video naming convention: letter_a1_training.npy
        naming_style = "video",
        # 80/20 train/test split (only applies to legacy unsplit data)
        train_ratio  = 0.8,
        seed         = 42,
    )
