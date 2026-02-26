#!/usr/bin/env python3

'''
Run this file to build asl letter features from asl letter raws
'''

from pathlib import Path
from build_asl_features import build_features, IMAGE_EXTENSIONS

def label_getter(session_name, subfolder):
    """Get label from subfolder name (letter_a, letter_b, etc.)"""
    name = subfolder.name.lower()
    # Remove 'letter_' prefix if present, return uppercase letter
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
    )
