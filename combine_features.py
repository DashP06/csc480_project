# combine_features.py
from pathlib import Path
import shutil

LETTERS = Path("data/features/asl_letters")
WORDS   = Path("data/features/asl_words")
OUT     = Path("data/features/asl_combined")

def copy_split(src_root: Path, split: str, prefix: str):
    src_split = src_root / split
    if not src_split.exists():
        raise FileNotFoundError(f"Missing: {src_split}")

    for npy in src_split.rglob("*.npy"):
        # Use parent folder as class if it exists (recommended layout)
        # Example: .../train/a/xxx.npy  -> class_name = "a"
        parent = npy.parent.name

        # If files are directly under train/ without class folders, fallback
        # to using the filename stem (you can customize this if needed).
        if parent.lower() in {"train", "test"}:
            class_name = npy.stem
        else:
            class_name = parent

        # Prefix to avoid collisions and keep labels unique
        dst_class = OUT / split / f"{prefix}{class_name.lower()}"
        dst_class.mkdir(parents=True, exist_ok=True)

        # Copy file; keep original name (fine because class folder isolates)
        shutil.copy2(npy, dst_class / npy.name)

def main():
    # Fresh create (optional). Comment out if you want incremental merging.
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    (OUT / "test").mkdir(parents=True, exist_ok=True)

    copy_split(LETTERS, "train", "letter_")
    copy_split(LETTERS, "test",  "letter_")
    copy_split(WORDS,   "train", "word_")
    copy_split(WORDS,   "test",  "word_")

    print(f"Done. Combined dataset at: {OUT}")

if __name__ == "__main__":
    main()