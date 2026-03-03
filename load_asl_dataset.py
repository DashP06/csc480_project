"""Load and download the csc480/asl_letters dataset from Hugging Face."""
from pathlib import Path

from huggingface_hub import login

login()

from datasets import load_dataset

# Save into this project directory no matter where the script is run from
PROJECT_ROOT = Path(__file__).resolve().parent
SAVE_DIR = PROJECT_ROOT / "asl_letters_dataset"

# Load the private dataset (downloads to ~/.cache/huggingface/datasets/ first)
print("Downloading from Hugging Face (cached in ~/.cache/huggingface/datasets/)...")
dataset = load_dataset("csc480/asl_letters")

# Save to disk in the project so it's explicitly on this machine
print(f"Saving to project folder: {SAVE_DIR}")
dataset.save_to_disk(str(SAVE_DIR))

print("Dataset downloaded and saved to:", SAVE_DIR)
print("Splits:", list(dataset.keys()))
for split_name, split_data in dataset.items():
    print(f"  {split_name}: {len(split_data)} examples")
