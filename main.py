#!/usr/bin/env python3
"""
main.py - Main pipeline for ASL dataset creation
================================================

This script orchestrates the complete pipeline:
1. Extract frames from videos (video_to_photos.py)
2. Extract MediaPipe features (run_asl_words.py / run_asl_letters.py)
3. Prepare training/testing datasets

Usage:
    python main.py --help
    python main.py --extract-words --input-dir <word_videos_dir>
    python main.py --extract-letters --input-dir <letter_videos_dir>
    python main.py --build-features --type words
    python main.py --build-features --type letters
    python main.py --full-pipeline --input-dir <videos_dir> --type words
"""

import argparse
import subprocess
import sys
from pathlib import Path


def extract_frames(input_dir, output_dir, video_type, frames=20):
    """
    Extract frames from videos.
    
    Args:
        input_dir: Directory containing video files
        output_dir: Where to save extracted frames
        video_type: "letter" or "word"
        frames: Number of frames to extract per video
    """
    print(f"\n{'='*70}")
    print(f"STEP 1: EXTRACTING FRAMES FROM {video_type.upper()} VIDEOS")
    print(f"{'='*70}")
    
    cmd = [
        sys.executable, "video_to_photos.py",
        "--input", input_dir,
        "--output", output_dir,
        "--type", video_type,
        "--frames", str(frames)
    ]
    
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"✗ Frame extraction failed!")
        sys.exit(1)
    
    print(f"\n✓ Frame extraction complete!")
    return output_dir


def build_features(video_type):
    """
    Build MediaPipe features from extracted frames.
    
    Args:
        video_type: "words" or "letters"
    """
    print(f"\n{'='*70}")
    print(f"STEP 2: BUILDING MEDIAPIPE FEATURES FOR {video_type.upper()}")
    print(f"{'='*70}")
    print("⚠️  This step is SLOW (MediaPipe takes 10-30 seconds per frame)")
    print("⚠️  Recommend running with more workers or overnight for large datasets")
    
    if video_type == "words":
        script = "run_asl_words.py"
    elif video_type == "letters":
        script = "run_asl_letters.py"
    else:
        print(f"✗ Invalid type: {video_type}. Use 'words' or 'letters'")
        sys.exit(1)
    
    cmd = [sys.executable, script]
    
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"✗ Feature extraction failed!")
        sys.exit(1)
    
    print(f"\n✓ Feature extraction complete!")


def show_summary():
    """Show summary of extracted data."""
    print(f"\n{'='*70}")
    print("DATASET SUMMARY")
    print(f"{'='*70}")
    
    # Check letter frames
    letters_dir = Path("data/raw/asl_letters")
    if letters_dir.exists():
        letter_folders = [d for d in letters_dir.iterdir() if d.is_dir() and d.name.startswith("letter_")]
        total_letter_frames = sum(len(list(d.rglob("*.jpg"))) for d in letter_folders)
        print(f"Letter frames: {len(letter_folders)} letters, {total_letter_frames} frames")
    
    # Check word frames
    words_dir = Path("data/raw/asl_words")
    if words_dir.exists():
        word_folders = [d for d in words_dir.iterdir() if d.is_dir() and d.name.startswith("word_")]
        total_word_frames = sum(len(list(d.rglob("*.jpg"))) for d in word_folders)
        print(f"Word frames:   {len(word_folders)} words, {total_word_frames} frames")
    
    # Check letter features
    letter_features = Path("data/features/asl_letters")
    if letter_features.exists():
        train = len(list((letter_features / "train").glob("*.npy"))) if (letter_features / "train").exists() else 0
        test = len(list((letter_features / "test").glob("*.npy"))) if (letter_features / "test").exists() else 0
        print(f"Letter features: {train} train, {test} test trajectories")
    
    # Check word features
    word_features = Path("data/features/asl_words")
    if word_features.exists():
        train = len(list((word_features / "train").glob("*.npy"))) if (word_features / "train").exists() else 0
        test = len(list((word_features / "test").glob("*.npy"))) if (word_features / "test").exists() else 0
        print(f"Word features:   {train} train, {test} test trajectories")
    
    print(f"{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(
        description="ASL Dataset Creation Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Extract frames from word videos
  python main.py --extract-words --input-dir data/raw/wlasl15_videos
  
  # Extract frames from letter videos
  python main.py --extract-letters --input-dir data/raw/letter_videos
  
  # Build features from extracted word frames
  python main.py --build-features --type words
  
  # Build features from extracted letter frames
  python main.py --build-features --type letters
  
  # Full pipeline: extract frames + build features
  python main.py --full-pipeline --input-dir data/raw/wlasl15 --type words
  
  # Show dataset summary
  python main.py --summary
        """
    )
    
    # Main actions
    parser.add_argument("--extract-words", action="store_true",
                       help="Extract frames from word videos")
    parser.add_argument("--extract-letters", action="store_true",
                       help="Extract frames from letter videos")
    parser.add_argument("--build-features", action="store_true",
                       help="Build MediaPipe features from frames")
    parser.add_argument("--full-pipeline", action="store_true",
                       help="Run full pipeline (extract + build features)")
    parser.add_argument("--summary", action="store_true",
                       help="Show dataset summary")
    
    # Parameters
    parser.add_argument("--input-dir", type=str,
                       help="Input directory containing videos")
    parser.add_argument("--output-dir", type=str, default="data/raw/asl_letters",
                       help="Output directory for extracted frames (default: data/raw/asl_letters for letters, data/raw/asl_words for words)")
    parser.add_argument("--type", type=str, choices=["words", "letters"],
                       help="Type of data: 'words' or 'letters'")
    parser.add_argument("--frames", type=int, default=20,
                       help="Number of frames to extract per video (default: 20)")
    
    args = parser.parse_args()
    
    # Show summary
    if args.summary:
        show_summary()
        return
    
    # Full pipeline
    if args.full_pipeline:
        if not args.input_dir:
            print("✗ --input-dir required for full pipeline")
            sys.exit(1)
        if not args.type:
            print("✗ --type required for full pipeline (words or letters)")
            sys.exit(1)
        
        video_type = "word" if args.type == "words" else "letter"
        output_dir = args.output_dir
        if args.type == "words" and output_dir == "data/raw/asl_letters":
            output_dir = "data/raw/asl_words"
        
        # Step 1: Extract frames
        extract_frames(args.input_dir, output_dir, video_type, args.frames)
        
        # Step 2: Build features
        build_features(args.type)
        
        # Show summary
        show_summary()
        return
    
    # Extract frames only
    if args.extract_words:
        if not args.input_dir:
            print("✗ --input-dir required")
            sys.exit(1)
        output_dir = "data/raw/asl_words" if args.output_dir == "data/raw/asl_letters" else args.output_dir
        extract_frames(args.input_dir, output_dir, "word", args.frames)
        show_summary()
        return
    
    if args.extract_letters:
        if not args.input_dir:
            print("✗ --input-dir required")
            sys.exit(1)
        extract_frames(args.input_dir, args.output_dir, "letter", args.frames)
        show_summary()
        return
    
    # Build features only
    if args.build_features:
        if not args.type:
            print("✗ --type required (words or letters)")
            sys.exit(1)
        build_features(args.type)
        show_summary()
        return
    
    # No action specified
    parser.print_help()


if __name__ == "__main__":
    main()
