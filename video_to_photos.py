#!/usr/bin/env python3
"""
video_to_photos.py
------------------
Extract frames from videos to build an ASL dataset compatible with the existing pipeline.

WHAT IT DOES
------------
This script processes video files organized by person/session and letter, extracting exactly
20 frames per video (evenly spaced across the duration). The output structure matches the 
existing data/raw/asl_letters format used by auto_asl_dataset.py, so extracted frames can be 
processed with build_asl_features.py to create trajectory-based training datasets.

INPUT STRUCTURE
---------------
You can organize your input videos in two ways:

Option 1 - Session folders with letter videos:
  input_videos/
    person1/
      A.mp4
      B.mp4
      C.mp4
      ...
    person2/
      A.mp4
      B.mp4
      ...

Option 2 - Flat structure with naming convention:
  input_videos/
    person1_A.mp4
    person1_B.mp4
    person2_A.mp4
    ...

OUTPUT STRUCTURE
----------------
  data/raw/asl_letters/
    person1_TIMESTAMP/
      A/
        person1_A_0000.jpg
        person1_A_0001.jpg
        ...  (20 frames per video)
      B/
        person1_B_0000.jpg
        ...

USAGE
-----
Basic usage (extracts 20 frames per video by default):
  python video_to_photos.py --input input_videos --output data/raw/asl_letters

Specify number of frames to extract:
  python video_to_photos.py --input input_videos --output data/raw/asl_letters --frames 20

Set image dimensions and quality:
  python video_to_photos.py --input input_videos --output data/raw/asl_letters --width 640 --height 480 --quality 85

Run feature extraction automatically after frame extraction:
  python video_to_photos.py --input input_videos --output data/raw/asl_letters --extract_features

Preview what will be processed (dry run):
  python video_to_photos.py --input input_videos --output data/raw/asl_letters --dry_run

PARAMETERS
----------
  --input, -i         : Input directory containing video files
  --output, -o        : Output directory (default: data/raw/asl_letters)
  --frames            : Number of frames to extract per video (default: 20)
  --width             : Output image width (default: 640)
  --height            : Output image height (default: 480)
  --quality           : JPEG quality 1-100 (default: 85)
  --extract_features  : Run feature extraction after frame extraction
  --dry_run           : Show what would be processed without extracting frames
"""

import os
import sys
import cv2
import argparse
import subprocess
from pathlib import Path
from datetime import datetime

# Valid video extensions
VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.m4v', '.mpg', '.mpeg', '.wmv'}

# Valid letter names (A-Z)
VALID_LETTERS = set('ABCDEFGHIJKLMNOPQRSTUVWXYZ')

# Default settings
DEFAULT_OUTPUT_DIR = "data/raw/asl_letters"
DEFAULT_FRAMES_PER_VIDEO = 20  # Extract exactly 20 frames per video for trajectory grouping
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480
DEFAULT_QUALITY = 85
DEFAULT_TYPE = "letter"  # "letter" or "word"


def discover_videos(input_dir, video_type="letter"):
    """
    Discover video files organized by person/session and label (letter or word).
    
    Args:
        input_dir: Path to directory containing videos
        video_type: "letter" or "word" - determines validation and structure
    
    Returns a dict: {person_name: {label: [video_paths]}}
    
    Supports three input structures:
    1. Folders per person with label-named videos: person1/A.mp4, person1/B.mp4
    2. Flat structure with naming: person1_A.mp4, person1_B.mp4
    3. Word datasets (WLASL-style): word/word_00001.mp4, word/word_00002.mp4
       where folder name is the word label
    """
    input_path = Path(input_dir)
    if not input_path.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    
    videos = {}  # {person: {label: [paths]}}
    
    # Get all video files in the input directory
    flat_videos = [f for f in input_path.iterdir() 
                   if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS]
    
    # Check for folder structure
    person_folders = [d for d in input_path.iterdir() if d.is_dir()]
    
    # Special case: If we have flat videos in word mode and all start with the same prefix (folder name),
    # treat this as a word dataset folder
    if flat_videos and video_type == "word" and not person_folders:
        folder_name = input_path.name.lower()
        all_start_with_folder = all(
            f.stem.lower().startswith(folder_name) for f in flat_videos
        )
        
        if all_start_with_folder:
            print(f"Detected word dataset folder: {folder_name}")
            videos[folder_name] = {folder_name: flat_videos}
            return videos
    
    if person_folders:
        print(f"Detected folder structure in {input_dir}")
        for person_dir in sorted(person_folders):
            person_name = person_dir.name.lower().replace(" ", "_")
            person_videos = {}
            
            # Get all video files in this folder
            video_files = [f for f in sorted(person_dir.iterdir()) 
                          if f.suffix.lower() in VIDEO_EXTENSIONS]
            
            if not video_files:
                continue
            
            # For word type, check if this is a word dataset structure
            # (all videos start with the folder name)
            if video_type == "word":
                folder_name = person_dir.name.lower()
                all_start_with_folder = all(
                    f.stem.lower().startswith(folder_name) for f in video_files
                )
                
                if all_start_with_folder:
                    # This is a word dataset folder (e.g., brother/brother_*.mp4)
                    # Treat folder name as the label, all videos are instances
                    print(f"  Detected word dataset folder: {folder_name}")
                    person_videos[folder_name] = video_files
                    videos[person_name] = person_videos
                    continue
            
            # Standard processing: extract label from each video filename
            for video_file in video_files:
                # Extract label from filename (stem without extension)
                label = video_file.stem
                
                # Handle cases like "letter_A.mp4" or "A.mp4" or "asl_brother.mp4"
                if '_' in label:
                    label = label.split('_')[-1]
                
                # Validate based on type
                if video_type == "letter":
                    label = label.upper()
                    if label not in VALID_LETTERS:
                        print(f"  Warning: Skipping {video_file.name} (not a valid letter A-Z)")
                        continue
                else:  # word type
                    label = label.lower()
                
                if label not in person_videos:
                    person_videos[label] = []
                person_videos[label].append(video_file)
            
            if person_videos:
                videos[person_name] = person_videos
    
    # Process remaining flat videos (person_label.mp4 pattern)
    if flat_videos:
        print(f"Detected flat file structure in {input_dir}")
        for video_file in sorted(flat_videos):
            # Try to parse person_label pattern
            parts = video_file.stem.split('_')
            if len(parts) >= 2:
                person_name = '_'.join(parts[:-1]).lower()
                label = parts[-1]
                
                # Validate based on type
                if video_type == "letter":
                    label = label.upper()
                    if label not in VALID_LETTERS:
                        print(f"  Warning: Skipping {video_file.name} (not a valid letter A-Z)")
                        continue
                else:  # word type
                    label = label.lower()
                
                if person_name not in videos:
                    videos[person_name] = {}
                if label not in videos[person_name]:
                    videos[person_name][label] = []
                videos[person_name][label].append(video_file)
            else:
                print(f"  Warning: Skipping {video_file.name} (expected format: person_label.mp4)")
    
    return videos


def extract_frames_from_video(video_path, output_dir, person_name, label, 
                             frames_to_extract, width, height, quality, video_type="letter"):
    """
    Extract exactly N frames from a video, evenly spaced across the duration.
    Each video's frames are saved in a separate subfolder: label/video_id/frames.jpg
    
    Args:
        label: Letter (A-Z) or word (brother, call, etc.)
        video_type: "letter" or "word" - affects naming convention
    
    Returns the number of frames extracted.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"    Error: Could not open video {video_path}")
        return 0
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    
    print(f"    Video: {video_path.name}")
    print(f"      Duration: {duration:.1f}s, FPS: {fps:.1f}, Total frames: {total_frames}")
    
    if total_frames < frames_to_extract:
        print(f"      Warning: Video has only {total_frames} frames, requested {frames_to_extract}")
        frames_to_extract = total_frames
    
    # Create output directories: label/video_id/
    label_dir = Path(output_dir) / label
    video_id = video_path.stem  # e.g., "no_38524" from "no_38524.mp4"
    video_dir = label_dir / video_id
    video_dir.mkdir(parents=True, exist_ok=True)
    
    # Calculate which frame indices to extract (evenly spaced)
    frame_indices = set()
    if frames_to_extract > 1:
        step = (total_frames - 1) / (frames_to_extract - 1)
        frame_indices = {int(i * step) for i in range(frames_to_extract)}
    elif frames_to_extract == 1:
        frame_indices = {total_frames // 2}  # Middle frame
    
    # Extract frames
    frame_count = 0
    extracted_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Check if we should extract this frame
        if frame_count in frame_indices:
            # Resize frame
            frame_resized = cv2.resize(frame, (width, height))
            
            # Save frame with appropriate naming
            # For word datasets (label starts with "word_"), use just the label portion as filename
            if label.startswith("word_"):
                # Word video: save as word_brother_0000.jpg, word_call_0001.jpg, etc.
                output_filename = video_dir / f"{label}_{extracted_count:04d}.jpg"
            else:
                # Letter video: save as person_letter_0000.jpg format
                output_filename = video_dir / f"{person_name}_{label}_{extracted_count:04d}.jpg"
            
            cv2.imwrite(str(output_filename), frame_resized, 
                       [cv2.IMWRITE_JPEG_QUALITY, quality])
            
            extracted_count += 1
        
        frame_count += 1
    
    cap.release()
    print(f"      Extracted {extracted_count} frames → {label}/{video_id}/")
    
    return extracted_count


def process_videos(videos, output_base, frames_per_video, width, height, quality, video_type="letter", dry_run=False):
    """
    Process all discovered videos and extract frames.
    
    Returns: {person: session_dir_path}
    """
    session_dirs = {}
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    total_videos = sum(len(letters) for person_videos in videos.values() for letters in person_videos.values())
    total_frames = 0
    processed_videos = 0
    
    print(f"\n{'='*70}")
    print(f"Processing {total_videos} videos from {len(videos)} people")
    print(f"Frame extraction: {frames_per_video} frames per video (evenly spaced)")
    print(f"Output resolution: {width}x{height}, JPEG quality: {quality}")
    if dry_run:
        print("DRY RUN MODE - No frames will be extracted")
    print(f"{'='*70}\n")
    
    for person_name, person_videos in sorted(videos.items()):
        # For word type, save directly to word_* folders (no timestamp session)
        if video_type == "word":
            session_dir = Path(output_base)
            output_dir = session_dir
            print(f"Word: {person_name}")
        else:
            # For letters, create timestamped session directories
            session_name = f"{person_name}_{timestamp}"
            session_dir = Path(output_base) / session_name
            output_dir = session_dir
            session_dirs[person_name] = session_dir
            
            if not dry_run:
                session_dir.mkdir(parents=True, exist_ok=True)
            
            print(f"Person: {person_name}")
            print(f"  Session directory: {session_dir}/")
        
        print(f"  Labels: {sorted(person_videos.keys())}")
        
        for label, video_list in sorted(person_videos.items()):
            # For word type, prefix label with "word_"
            output_label = f"word_{label}" if video_type == "word" else label
            print(f"\n  Label {output_label}:")
            
            for video_path in video_list:
                processed_videos += 1
                
                if dry_run:
                    print(f"    Would process: {video_path}")
                else:
                    frames = extract_frames_from_video(
                        video_path, output_dir, person_name, output_label,
                        frames_per_video, width, height, quality, video_type
                    )
                    total_frames += frames
        
        print()
    
    print(f"{'='*70}")
    print(f"EXTRACTION COMPLETE")
    print(f"{'='*70}")
    print(f"Processed: {processed_videos} videos")
    if not dry_run:
        print(f"Extracted: {total_frames} frames")
        print(f"Output location: {output_base}/")
        print(f"Session directories: {len(session_dirs)}")
        for person, session_dir in session_dirs.items():
            print(f"  {person} → {session_dir.name}/")
    
    return session_dirs


def run_feature_extraction(session_dirs, script_dir):
    """
    Run extract_asl_features.py on the extracted frames.
    """
    extractor_script = script_dir / "extract_asl_features.py"
    if not extractor_script.exists():
        print(f"\nWarning: extract_asl_features.py not found at {extractor_script}")
        return
    
    print(f"\n{'='*70}")
    print("RUNNING FEATURE EXTRACTION")
    print(f"{'='*70}\n")
    
    for person, session_dir in session_dirs.items():
        features_dir = session_dir.parent / f"{session_dir.name}_features"
        print(f"Extracting features: {session_dir.name}/ → {features_dir.name}/")
        
        result = subprocess.run(
            [sys.executable, str(extractor_script), 
             "--input_dir", str(session_dir),
             "--output_dir", str(features_dir)],
            cwd=str(script_dir),
        )
        
        if result.returncode == 0:
            print(f"  ✓ Feature extraction complete\n")
        else:
            print(f"  ✗ Feature extraction failed\n")


def main():
    parser = argparse.ArgumentParser(
        description='Extract frames from videos to build ASL training dataset',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split('USAGE')[1] if 'USAGE' in __doc__ else ''
    )
    
    parser.add_argument('-i', '--input', required=True,
                       help='Input directory containing video files')
    parser.add_argument('-o', '--output', default=DEFAULT_OUTPUT_DIR,
                       help=f'Output directory (default: {DEFAULT_OUTPUT_DIR})')
    parser.add_argument('--frames', type=int, default=DEFAULT_FRAMES_PER_VIDEO,
                       help=f'Number of frames to extract per video (default: {DEFAULT_FRAMES_PER_VIDEO})')
    parser.add_argument('--width', type=int, default=DEFAULT_WIDTH,
                       help=f'Output image width (default: {DEFAULT_WIDTH})')
    parser.add_argument('--height', type=int, default=DEFAULT_HEIGHT,
                       help=f'Output image height (default: {DEFAULT_HEIGHT})')
    parser.add_argument('--quality', type=int, default=DEFAULT_QUALITY,
                       help=f'JPEG quality 1-100 (default: {DEFAULT_QUALITY})')
    parser.add_argument('--type', choices=['letter', 'word'], default=DEFAULT_TYPE,
                       help=f'Type of ASL signs: "letter" for A-Z, "word" for signs like "brother" (default: {DEFAULT_TYPE})')
    parser.add_argument('--extract_features', action='store_true',
                       help='Run feature extraction after frame extraction')
    parser.add_argument('--dry_run', action='store_true',
                       help='Show what would be processed without extracting frames')
    
    args = parser.parse_args()
    
    # Validate parameters
    if args.quality < 1 or args.quality > 100:
        parser.error("JPEG quality must be between 1 and 100")
    
    if args.frames < 1:
        parser.error("Number of frames must be at least 1")
    
    # Discover videos
    try:
        videos = discover_videos(args.input, video_type=args.type)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    
    if not videos:
        print(f"No videos found in {args.input}")
        print("\nExpected structure:")
        if args.type == "letter":
            print("  Option 1: person_folders/A.mp4, person_folders/B.mp4, ...")
            print("  Option 2: person_A.mp4, person_B.mp4, ...")
        else:
            print("  Option 1: person_folders/brother.mp4, person_folders/call.mp4, ...")
            print("  Option 2: person_brother.mp4, person_call.mp4, ...")
        return 1
    
    # Process videos
    session_dirs = process_videos(
        videos, args.output, args.frames, 
        args.width, args.height, args.quality,
        video_type=args.type,
        dry_run=args.dry_run
    )
    
    # Optionally run feature extraction
    if args.extract_features and not args.dry_run and session_dirs:
        script_dir = Path(__file__).parent
        run_feature_extraction(session_dirs, script_dir)
    
    print("\n✓ All done!")
    return 0


if __name__ == '__main__':
    sys.exit(main())
