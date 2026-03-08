#!/usr/bin/env python3
"""
main.py - Main pipeline for ASL dataset creation
================================================

This script orchestrates the complete pipeline:
1. Extract frames from videos (video_to_photos.py)
2. Extract MediaPipe features (run_asl_words.py / run_asl_letters.py)
3. Prepare training/testing datasets
4. Combine letter+word features (combine_features.py)
5. Grid-search RNN hyperparameters (grid_search.py)
6. Train final RNN model (train_rnn.py)

Usage:
    python main.py --help
    python main.py --extract-words --input-dir <word_videos_dir>
    python main.py --extract-letters --input-dir <letter_videos_dir>
    python main.py --build-features --type words
    python main.py --build-features --type letters
    python main.py --full-pipeline --input-dir <videos_dir> --type words
    python main.py --combine-features
    python main.py --grid-search
    python main.py --train-rnn --use-grid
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


def combine_features():
    """Combine letter and word feature sets into one dataset for RNN training."""
    print(f"\n{'='*70}")
    print("STEP 3: COMBINING LETTER + WORD FEATURES")
    print(f"{'='*70}")

    cmd = [sys.executable, "combine_features.py"]
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print("✗ Feature combination failed!")
        sys.exit(1)

    print("\n✓ Feature combination complete!")


def run_grid_search(hierarchical: bool):
    """Run RNN hyperparameter grid search (selects on validation split)."""
    print(f"\n{'='*70}")
    print("STEP 4: RUNNING RNN GRID SEARCH (VALIDATION-BASED)")
    print(f"{'='*70}")
    print("⚠️  This can take a long time depending on dataset size and hardware.")

    cmd = [sys.executable, "grid_search.py"]
    if hierarchical:
        cmd.append("--hierarchical")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print("✗ Grid search failed!")
        sys.exit(1)

    print("\n✓ Grid search complete!")


def train_rnn(
    epochs,
    use_grid,
    selection_split,
    val_ratio,
    fresh,
    no_resume,
    class_balance,
    label_smoothing,
    hierarchical,
):
    """Train RNN model on combined features."""
    print(f"\n{'='*70}")
    print("STEP 5: TRAINING RNN")
    print(f"{'='*70}")

    cmd = [
        sys.executable,
        "train_rnn.py",
        "--selection-split",
        selection_split,
        "--val-ratio",
        str(val_ratio),
    ]
    if epochs is not None:
        cmd.extend(["--epochs", str(epochs)])
    if use_grid:
        cmd.append("--use-grid")
    if fresh:
        cmd.append("--fresh")
    if no_resume:
        cmd.append("--no-resume")
    if class_balance:
        cmd.append("--class-balance")
    if label_smoothing > 0.0:
        cmd.extend(["--label-smoothing", str(label_smoothing)])
    if hierarchical:
        cmd.append("--hierarchical")

    result = subprocess.run(cmd)
    if result.returncode != 0:
        print("✗ RNN training failed!")
        sys.exit(1)

    print("\n✓ RNN training complete!")


def show_summary():
    """Show summary of extracted data."""
    image_exts = {".jpg", ".jpeg", ".png", ".bmp"}

    def count_images(root: Path) -> int:
        if not root.exists():
            return 0
        return sum(1 for p in root.rglob("*") if p.is_file() and p.suffix.lower() in image_exts)

    def count_feature_files(root: Path) -> tuple[int, int]:
        train_dir = root / "train"
        test_dir = root / "test"
        train_count = len(list(train_dir.rglob("*.npy"))) if train_dir.exists() else 0
        test_count = len(list(test_dir.rglob("*.npy"))) if test_dir.exists() else 0
        return train_count, test_count

    print(f"\n{'='*70}")
    print("DATASET SUMMARY")
    print(f"{'='*70}")
    
    # Check letter frames
    letters_dir = Path("data/raw/asl_letters")
    if letters_dir.exists():
        train_dir = letters_dir / "train"
        test_dir = letters_dir / "test"
        if train_dir.exists() and test_dir.exists():
            labels = {d.name for d in train_dir.iterdir() if d.is_dir()}
            labels.update({d.name for d in test_dir.iterdir() if d.is_dir()})
            total_letter_frames = count_images(train_dir) + count_images(test_dir)
        else:
            labels = set()
            for session_dir in letters_dir.iterdir():
                if not session_dir.is_dir():
                    continue
                labels.update({d.name for d in session_dir.iterdir() if d.is_dir()})
            total_letter_frames = count_images(letters_dir)
        print(f"Letter frames: {len(labels)} letters, {total_letter_frames} frames")
    
    # Check word frames
    words_dir = Path("data/raw/asl_words")
    if words_dir.exists():
        train_dir = words_dir / "train"
        test_dir = words_dir / "test"
        if train_dir.exists() and test_dir.exists():
            labels = {d.name for d in train_dir.iterdir() if d.is_dir()}
            labels.update({d.name for d in test_dir.iterdir() if d.is_dir()})
            total_word_frames = count_images(train_dir) + count_images(test_dir)
        else:
            labels = set()
            for session_dir in words_dir.iterdir():
                if not session_dir.is_dir():
                    continue
                labels.update({d.name for d in session_dir.iterdir() if d.is_dir()})
            total_word_frames = count_images(words_dir)
        print(f"Word frames:   {len(labels)} words, {total_word_frames} frames")
    
    # Check letter features
    letter_features = Path("data/features/asl_letters")
    if letter_features.exists():
        train, test = count_feature_files(letter_features)
        print(f"Letter features: {train} train, {test} test trajectories")
    
    # Check word features
    word_features = Path("data/features/asl_words")
    if word_features.exists():
        train, test = count_feature_files(word_features)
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

  # Combine letter + word features
  python main.py --combine-features

  # Run validation-based RNN grid search
  python main.py --grid-search

  # Train RNN with best grid config
  python main.py --train-rnn --use-grid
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
    parser.add_argument("--combine-features", action="store_true",
                       help="Combine letter and word features into data/features/asl_combined")
    parser.add_argument("--grid-search", action="store_true",
                       help="Run RNN grid search on combined features (selects by validation accuracy)")
    parser.add_argument("--train-rnn", action="store_true",
                       help="Train RNN on combined features")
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
    parser.add_argument("--train-epochs", type=int, default=None,
                       help="Epochs for --train-rnn (default: use train_rnn.py default, or grid epochs with --use-grid)")
    parser.add_argument("--use-grid", action="store_true",
                       help="With --train-rnn, load best hyperparameters from results/combined_best_config.json")
    parser.add_argument("--selection-split", type=str, choices=["test", "val", "train_eval"], default="val",
                       help="Checkpoint selection split for --train-rnn (default: val; use train_eval for final refit)")
    parser.add_argument("--val-ratio", type=float, default=0.2,
                       help="Validation ratio for --train-rnn when --selection-split=val (default: 0.2)")
    parser.add_argument("--fresh", action="store_true",
                       help="With --train-rnn, force fresh start (ignore checkpoint)")
    parser.add_argument("--no-resume", action="store_true",
                       help="With --train-rnn, disable checkpoint resume")
    parser.add_argument("--class-balance", action="store_true",
                       help="With --train-rnn, enable inverse-frequency class-balanced loss")
    parser.add_argument("--label-smoothing", type=float, default=0.0,
                       help="With --train-rnn, label smoothing in [0,1) (default: 0.0)")
    parser.add_argument("--hierarchical", action="store_true",
                       help="Use shared-backbone hierarchical model (letter/word root + subgroup head) for grid-search/train")
    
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

    ran_modeling_step = False

    if args.combine_features:
        combine_features()
        ran_modeling_step = True

    if args.grid_search:
        run_grid_search(hierarchical=args.hierarchical)
        ran_modeling_step = True

    if args.train_rnn:
        if args.train_epochs is not None and args.train_epochs < 1:
            print("✗ --train-epochs must be >= 1")
            sys.exit(1)
        if not (0.0 <= args.label_smoothing < 1.0):
            print("✗ --label-smoothing must be in [0, 1)")
            sys.exit(1)
        train_rnn(
            epochs=args.train_epochs,
            use_grid=args.use_grid,
            selection_split=args.selection_split,
            val_ratio=args.val_ratio,
            fresh=args.fresh,
            no_resume=args.no_resume,
            class_balance=args.class_balance,
            label_smoothing=args.label_smoothing,
            hierarchical=args.hierarchical,
        )
        ran_modeling_step = True

    if ran_modeling_step:
        return

    # No action specified
    parser.print_help()


if __name__ == "__main__":
    main()
