import cv2
import os
import subprocess
import sys
import time
from datetime import datetime
from dotenv import load_dotenv
from huggingface_hub import upload_folder

# Configuration
DATASET_NAME = "asl_dataset"
IMAGES_PER_LETTER = 100
CAPTURE_INTERVAL = 0.1  # Capture every 0.1 seconds (10 images/sec)
PREP_TIME = 3  # Seconds to prepare for each letter
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
JPEG_QUALITY = 85

# Hugging face login (only required if you haven't already run `huggingface-cli login`)
load_dotenv()
hf_token = os.getenv("HF_TOKEN")

# Setup
letters = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
# letters = list("A")
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
base_dir = f"{DATASET_NAME}_{timestamp}"
os.makedirs(base_dir, exist_ok=True)

print("=" * 60)
print("AUTOMATED ASL ALPHABET DATASET COLLECTOR")
print("=" * 60)
print(f"\nDataset will be saved to: {base_dir}/")
print(f"Capturing {IMAGES_PER_LETTER} images per letter")

# Get participant name
print("\n" + "=" * 60)
person_name = input("Enter first name (lowercase, no spaces): ").strip().lower()
person_name = person_name.replace(" ", "_")  # Replace spaces with underscores
if not person_name:
    person_name = "person"
print(f"Images will be saved with prefix: {person_name}_")
print("=" * 60)
print(f"\nInstructions:")
print("  1. Position yourself so your head, shoulders, and hands are visible")
print("  2. When a letter appears, make that sign")
print("  3. Hold the sign and vary position slightly (tilt, rotate, move)")
print("  4. The script will auto-capture images")
print("  5. Press 'q' at any time to quit")
print("=" * 60)
print("\nPress ENTER to start...")
input()

# Initialize camera
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("Error: Could not open camera")
    exit()

total_images = 0
start_time = time.time()

for letter_idx, letter in enumerate(letters):
    letter_dir = os.path.join(base_dir, letter)
    os.makedirs(letter_dir, exist_ok=True)
    
    # Countdown phase
    print(f"\n{'='*60}")
    print(f"Letter {letter_idx + 1}/26: {letter}")
    print(f"{'='*60}")
    print("Press ENTER when ready to start...")
    print("Press ENTER in the video window to start...")

    # Wait for user to press enter for next letter
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        display = cv2.resize(frame, (IMAGE_WIDTH, IMAGE_HEIGHT))
        cv2.putText(display, f"Next: {letter.upper()} Press ENTER to start",
                    (50, 240), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 255), 2)

        cv2.imshow('ASL Dataset Collector', display)

        key = cv2.waitKey(1) & 0xFF
        if key == 13:   # 13 = Enter key
            break
        if key == ord('q'):
            cap.release()
            cv2.destroyAllWindows()
            exit()

    
    countdown_start = time.time()
    while time.time() - countdown_start < PREP_TIME:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Crop to maintain aspect ratio (4:3 for 640x480 output)
        # Camera is 1280x720, crop to 960x720, then resize to 640x480
        h, w = frame.shape[:2]
        target_aspect = IMAGE_WIDTH / IMAGE_HEIGHT  # 640/480 = 1.333 (4:3)
        current_aspect = w / h
        
        if current_aspect > target_aspect:
            # Too wide, crop width
            new_w = int(h * target_aspect)
            start_x = (w - new_w) // 2
            frame = frame[:, start_x:start_x + new_w]
        else:
            # Too tall, crop height
            new_h = int(w / target_aspect)
            start_y = (h - new_h) // 2
            frame = frame[start_y:start_y + new_h, :]
        
        # Now resize to target resolution
        frame_resized = cv2.resize(frame, (IMAGE_WIDTH, IMAGE_HEIGHT))
        
        # Create display frame
        display = frame_resized.copy()
        
        # Calculate countdown
        remaining = PREP_TIME - (time.time() - countdown_start)
        
        # Add text overlay
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        # Letter display (large)
        cv2.putText(display, f"LETTER: {letter}", 
                   (50, 80), font, 2, (0, 255, 0), 4)
        
        # Countdown
        cv2.putText(display, f"Get ready: {int(remaining) + 1}", 
                   (50, 140), font, 1.2, (0, 255, 255), 3)
        
        # Progress
        progress = f"{letter_idx + 1}/26 letters"
        cv2.putText(display, progress, 
                   (50, 430), font, 0.7, (255, 255, 255), 2)
        
        cv2.imshow('ASL Dataset Collector', display)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n\nQuitting...")
            cap.release()
            cv2.destroyAllWindows()
            exit()
    
    # Capture phase
    print(f"Capturing {IMAGES_PER_LETTER} images for '{letter}'...")
    capture_count = 0
    capture_start = time.time()
    last_capture = 0
    
    while capture_count < IMAGES_PER_LETTER:
        ret, frame = cap.read()
        if not ret:
            break
        
        current_time = time.time() - capture_start
        
        # Capture at intervals
        if current_time - last_capture >= CAPTURE_INTERVAL:
            # Crop to maintain aspect ratio (same as countdown phase)
            h, w = frame.shape[:2]
            target_aspect = IMAGE_WIDTH / IMAGE_HEIGHT
            current_aspect = w / h
            
            if current_aspect > target_aspect:
                # Too wide, crop width
                new_w = int(h * target_aspect)
                start_x = (w - new_w) // 2
                frame_cropped = frame[:, start_x:start_x + new_w]
            else:
                # Too tall, crop height
                new_h = int(w / target_aspect)
                start_y = (h - new_h) // 2
                frame_cropped = frame[start_y:start_y + new_h, :]
            
            # Resize and save
            frame_resized = cv2.resize(frame_cropped, (IMAGE_WIDTH, IMAGE_HEIGHT))
            filename = os.path.join(letter_dir, f"{person_name}_{letter}_{capture_count:04d}.jpg")
            cv2.imwrite(filename, frame_resized, 
                       [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            
            capture_count += 1
            total_images += 1
            last_capture = current_time
        
        # Create display with proper aspect ratio
        h, w = frame.shape[:2]
        target_aspect = IMAGE_WIDTH / IMAGE_HEIGHT
        current_aspect = w / h
        
        if current_aspect > target_aspect:
            # Too wide, crop width
            new_w = int(h * target_aspect)
            start_x = (w - new_w) // 2
            frame_display = frame[:, start_x:start_x + new_w]
        else:
            # Too tall, crop height
            new_h = int(w / target_aspect)
            start_y = (h - new_h) // 2
            frame_display = frame[start_y:start_y + new_h, :]
        
        display = cv2.resize(frame_display, (IMAGE_WIDTH, IMAGE_HEIGHT))
        
        # Add overlays
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        # Current letter
        cv2.putText(display, f"CAPTURING: {letter}", 
                   (50, 80), font, 2, (0, 255, 0), 4)
        
        # Progress bar
        bar_width = 500
        bar_height = 30
        bar_x = 50
        bar_y = 350
        
        # Background bar
        cv2.rectangle(display, (bar_x, bar_y), 
                     (bar_x + bar_width, bar_y + bar_height), 
                     (100, 100, 100), -1)
        
        # Progress bar
        progress_width = int((capture_count / IMAGES_PER_LETTER) * bar_width)
        cv2.rectangle(display, (bar_x, bar_y), 
                     (bar_x + progress_width, bar_y + bar_height), 
                     (0, 255, 0), -1)
        
        # Text on bar
        cv2.putText(display, f"{capture_count}/{IMAGES_PER_LETTER} images", 
                   (bar_x + 150, bar_y + 22), font, 0.7, (255, 255, 255), 2)
        
        # Overall progress
        cv2.putText(display, f"Letter {letter_idx + 1}/26 | Total: {total_images} images", 
                   (50, 430), font, 0.7, (255, 255, 255), 2)
        
        # Tips
        cv2.putText(display, "TIP: Slowly move/rotate your hand", 
                   (50, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        cv2.imshow('ASL Dataset Collector', display)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n\nQuitting...")
            cap.release()
            cv2.destroyAllWindows()
            exit()
    
    print(f"[DONE] Completed '{letter}' - {capture_count} images captured")
    
    # Brief pause between letters
    time.sleep(0.5)

# Cleanup
cap.release()
cv2.destroyAllWindows()

# Summary
elapsed_time = time.time() - start_time
print("\n" + "=" * 60)
print("DATASET COLLECTION COMPLETE!")
print("=" * 60)
print(f"Total images captured: {total_images}")
print(f"Total time: {elapsed_time/60:.1f} minutes")
print(f"Dataset saved to: {base_dir}/")
print(f"\nDataset structure:")
print(f"  {base_dir}/")
for letter in letters:
    print(f"    |-- {letter}/ ({IMAGES_PER_LETTER} images)")

# Calculate folder size
total_size = 0
for dirpath, dirnames, filenames in os.walk(base_dir):
    for filename in filenames:
        filepath = os.path.join(dirpath, filename)
        total_size += os.path.getsize(filepath)

print(f"\nTotal dataset size: {total_size / (1024*1024):.1f} MB")

# Optionally run feature extraction on the generated images (input for extract_asl_features)
script_dir = os.path.dirname(os.path.abspath(__file__))
extractor_script = os.path.join(script_dir, "extract_asl_features.py")
features_dir = os.path.join(base_dir, "features")
while True:
    run_extract = input("\nRun feature extraction on this dataset? (y/n): ").strip().lower()
    if run_extract in ("y", "yes"):
        if not os.path.isfile(extractor_script):
            print(f"Feature extractor not found: {extractor_script}")
            break
        print(f"Running feature extractor: {base_dir} → {features_dir}")
        result = subprocess.run(
            [sys.executable, extractor_script, "--input_dir", base_dir, "--output_dir", features_dir],
            cwd=script_dir,
        )
        if result.returncode == 0:
            print("Feature extraction complete.")
        else:
            print("Feature extraction failed (see above).")
        break
    elif run_extract in ("n", "no"):
        print("Skipping feature extraction. You can run it later with:")
        print(f"  python extract_asl_features.py --input_dir {base_dir} --output_dir <output_path>")
        break
    else:
        print("Please enter 'y' or 'n'.")

repo_id = "csc480/asl_letters"

# Subfolder name includes participant name + timestamp
subfolder_name = f"{person_name}_{timestamp}"

while True:
    confirm = input(f"\nDataset captured in '{base_dir}'. Do you want to upload it? (y/n): ").strip().lower()
    if confirm in ("y", "yes"):
        upload_folder(
            folder_path=base_dir,          # your generated dataset folder
            repo_id=repo_id,
            repo_type="dataset",
            path_in_repo=subfolder_name,    # upload into subfolder
            token=hf_token
        )
        print(f"Upload complete: https://huggingface.co/datasets/{repo_id}")
        break
    elif confirm in ("n", "no"):
        print("\nUpload canceled. Dataset is saved locally at:", base_dir)
        break
    else:
        print("Please enter 'y' or 'n'.")

print("\nAll done!")
