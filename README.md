# csc480_project

**Project Dashboard:**  
[https://github.com/users/DashP06/projects/2](https://github.com/users/DashP06/projects/2)

**Hugging Face:**  
[https://huggingface.co/csc480](https://huggingface.co/csc480)   
Two hugging face datasets: `asl_letters` and `asl_words`
[Click this to accept invite](https://huggingface.co/organizations/csc480/share/xfyFJVXEStvkuwspMWyqKsWJhuJrinWHEM)

**Kaggle Dataset:**  
[https://www.kaggle.com/datasets/raiyanm/ml-project-wlasl15](https://www.kaggle.com/datasets/raiyanm/ml-project-wlasl15)

## Environment Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install all requirements:

```bash
pip install -r requirements.txt
```

## Downloading raw datasets

The datasets for training are hosted on kaggle and hugging face. You will need your own personal keys to download them.

If you have not already yet made a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Get packages

```bash
pip install -r requirements.txt
```

### Get your keys (if you have not yet already done so)

If you have not already made a .env file create one:

```
cp .env.example .env
```

---

**Kaggle**

1. Go to kaggle.com
2. Click profile icon in top right
3. Click settings
4. Scroll down to "API tokens (recommended)"
5. Click generate new token and give it a name
6. Copy from the top box "API TOKEN"
7. Paste in .env after `KAGGLE_API_TOKEN=`

---

**Hugging Face**

1. Sign up or log in to Hugging Face.
2. Click your profile icon -> Access Tokens -> + Create new token
3. Select Write as the token type
4. Copy the token value
5. Paste in .env after `HF_TOKEN=`

---

**Now you can download**
run `fetch_data.py`
It will take a while.
If new data is added you will need to run again with `force_redownload` set to `True`.
The kaggle dataset is kept but the hf dataset will be redownloaded.

## ASL Letter Dataset Instructions

Since we could not find an ASL letter dataset online that meets our criteria,  
we will capture our own images locally. This is **separate from the rest of the project**.  
Once we have enough data, it can be downloaded from the online hub, so this process does not need to be repeated.

---

### Join the Hugging Face Organization

[https://huggingface.co/organizations/csc480/share/xfyFJVXEStvkuwspMWyqKsWJhuJrinWHEM](https://huggingface.co/organizations/csc480/share/xfyFJVXEStvkuwspMWyqKsWJhuJrinWHEM)

---

### Create Account and Access Token

1. Sign up or log in to Hugging Face.
2. Click your profile icon -> Access Tokens -> + Create new token
3. Select Write as the token type
4. Copy the token value

---

### Create Your Local `.env` File

If it doesn’t exist yet:

```
cp .env.example .env
```

Paste your token after the equals sign in `.env`:

```
HF_TOKEN=<paste-your-token-here>
```

---

### Install Packages (Mac Example)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> Packages may differ if you are not using macOS.

---

### Run the Dataset Capture Script

```
python auto_asl_dataset.py
```

- The script may take a few seconds to start.
- On the first run, you may need to grant camera permissions and then run it again.
- Follow the prompts in the terminal and the video window that appears.

---

### Instructions for Capturing Letters

1. Position yourself so your head, shoulders, and hands are visible.
2. When a letter appears, make the corresponding sign.
3. Hold the sign and vary your position slightly (tilt, rotate, move).
4. The script will automatically capture images.
5. Press `q` at any time to quit.
6. Try to keep lighting and background consistent during a single session.
7. You can run this program multiple times with different backgrounds and lighting to expand the dataset.

---

### Terminal Confirmation Before Upload

After the last letter, the terminal will ask:

```
Dataset captured in '<local-folder>'. Do you want to upload it? (y/n):
```

- Enter `y` if you are happy with the images.
- Enter `n` to skip uploading, the dataset will remain stored locally.

> The video window **won’t close automatically** after the last letter.
> Do not close it; go to the terminal to confirm the upload. Pressing `q` early may prevent the upload.

---

### Notes

- Once the dataset has been successfully uploaded (verify in the organization), it is safe to delete the local copy.
- Local datasets are stored in timestamped folders (e.g., `dash_20260211_153000`) to avoid overwriting previous runs.

---

## Video to Photos Pipeline

If you already have video recordings of ASL signs, you can extract frames to build a trajectory-based training dataset. The video pipeline extracts exactly **20 frames per video** (evenly spaced) and converts them into the same format as photo-captured data.

**2-Step Process:**

1. `video_to_photos.py` - Extract 20 frames per video and split 80/20 into `data/raw/asl_letters/train|test/` or `data/raw/asl_words/train|test/` (use `--no_split` for legacy layout)
2. `run_asl_letters.py` or `run_asl_words.py` - Build trajectories with proper naming

**Supports both letter and word datasets:**

- Letters: Naming convention `letter_a1_training.npy`, `letter_b2_testing.npy`
- Words: Naming convention `word_brother1_training.npy`, `word_call2_testing.npy`

**Per-video frame structure (important for sequence order):**

- Letters: `data/raw/asl_letters/train/A/person1_A/person1_A_0000.jpg`
- Words: `data/raw/asl_words/train/word_brother/brother_07932/word_brother_0000.jpg`

---

## Quick Start Walkthrough (No Data Yet)

This is the full workflow from scratch.

### 1) Download word videos (WLASL15)

```bash
python fetch_data.py
```

This downloads to:

```
data/raw/raiyanm/ml-project-wlasl15/ml-project-asl-15-dataset/data/
```

### 2) Extract frames from word videos

Example: extract one word (fast)

```bash
python video_to_photos.py \
  --input data/raw/raiyanm/ml-project-wlasl15/ml-project-asl-15-dataset/data/brother \
  --output data/raw/asl_words \
  --type word \
  --frames 20
```

Extract all words (takes longer)

```bash
for word in brother call drink go help man mother no short tall what who why woman yes; do
  python video_to_photos.py \
    --input data/raw/raiyanm/ml-project-wlasl15/ml-project-asl-15-dataset/data/$word \
    --output data/raw/asl_words \
    --type word \
    --frames 20
done
```

### 3) Extract frames from letter videos (if you recorded your own)

```bash
python video_to_photos.py \
  --input path/to/letter_videos \
  --output data/raw/asl_letters \
  --type letter \
  --frames 20
```

### 4) Build MediaPipe features (slow but required)

```bash
# For words
python run_asl_words.py

# For letters
python run_asl_letters.py
```

### 5) Check summary

```bash
python main.py --summary
```

---

### Organizing Your Input Videos

You can organize your videos in two ways:

**Option 1: Folder per person/session**

```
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
```

**Option 2: Flat structure with naming convention**

```
input_videos/
  person1_A.mp4
  person1_B.mp4
  person2_A.mp4
  person2_B.mp4
  ...
```

---

### Run the Video-to-Photos Pipeline

**Step 1: Extract frames (20 frames per video, split 80/20)**

```bash
python video_to_photos.py --input input_videos --output data/raw/asl_letters
```

Optional parameters:

```bash
# Change number of frames per video
python video_to_photos.py --input input_videos --output data/raw/asl_letters --frames 20

# Customize image settings
python video_to_photos.py --input input_videos --output data/raw/asl_letters \
  --width 640 --height 480 --quality 85

# Preview without extracting
python video_to_photos.py --input input_videos --output data/raw/asl_letters --dry_run

# Adjust the split ratio and seed
python video_to_photos.py --input input_videos --output data/raw/asl_letters --train_ratio 0.8 --seed 42

# Disable split (legacy layout)
python video_to_photos.py --input input_videos --output data/raw/asl_letters --no_split
```

**Step 2: Build trajectory dataset**

For **letter-level signs:**

```bash
python run_asl_letters.py
```

For **word-level signs:**

```bash
python run_asl_words.py
```

This groups frames into 20-frame trajectories with automatic naming and 80-20 train/test split.

---

### Output Structure

**After Step 1 (frame extraction):**

```
data/raw/asl_letters/
  train/
    A/
      person1_A/
        person1_A_0000.jpg  through  person1_A_0019.jpg  (20 frames)
    B/
      person1_B/
        person1_B_0000.jpg  through  person1_B_0019.jpg  (20 frames)
  test/
    A/
      person2_A/
        person2_A_0000.jpg  through  person2_A_0019.jpg  (20 frames)
```

**After Step 2 (trajectory building):**

```
data/features/asl_videos/
  train/
    A/
      letter_a1_training.npy  (20 frames × features)
      letter_a2_training.npy
      ...
  test/
    A/
      letter_a1_testing.npy
      ...
```

---

### Tips for Video Capture

1. **Lighting**: Keep consistent lighting across all letters in a session
2. **Background**: Use a plain, contrasting background
3. **Framing**: Ensure head, shoulders, and both hands are always visible
4. **Duration**: Record 5-10 seconds per letter (provides good frame distribution)
5. **Movement**: Slightly vary hand position, rotation, and tilt during recording
6. **Quality**: Use at least 720p resolution for better feature extraction

---

## RNN Training + Grid Search

After you have both:

- `data/features/asl_letters/train|test/...`
- `data/features/asl_words/train|test/...`

you can run the modeling pipeline.

### 1) Combine features

```bash
python main.py --combine-features
```

This creates:

```
data/features/asl_combined/train/...
data/features/asl_combined/test/...
```

### 2) Grid search (good practice: tune on validation, not test)

```bash
python main.py --grid-search
```

`grid_search.py` now selects hyperparameters using a validation split from the training set (`selection_split=val`), and only records test accuracy as a reference metric.

Outputs:

- `results/combined_grid_results.csv`
- `results/combined_best_config.json`

### 3) Train final RNN

Use best grid config:

```bash
python main.py --train-rnn --use-grid --fresh
```

Legacy behavior (not recommended for tuning/selection):

```bash
python main.py --train-rnn --use-grid --selection-split test --fresh
```

### Optional one-liner

Run combine + grid + training in sequence:

```bash
python main.py --combine-features --grid-search --train-rnn --use-grid --fresh
```
