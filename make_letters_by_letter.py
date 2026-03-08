from pathlib import Path
import shutil

SRC = Path("data/raw/asl_letters")           # session-first: session/A/...
DST = Path("data/raw/asl_letters_by_letter") # letter-first: A/session_*.jpg

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

if DST.exists():
    shutil.rmtree(DST)
DST.mkdir(parents=True, exist_ok=True)

for session_dir in SRC.iterdir():
    if not session_dir.is_dir():
        continue
    session = session_dir.name

    for letter_dir in session_dir.iterdir():
        if not letter_dir.is_dir():
            continue

        letter = letter_dir.name.upper()
        if len(letter) != 1 or not letter.isalpha():
            continue

        out_letter = DST / letter
        out_letter.mkdir(parents=True, exist_ok=True)

        for img in letter_dir.rglob("*"):
            if img.suffix.lower() not in IMAGE_EXTS:
                continue
            out_name = f"{session}_{img.name}"
            shutil.copy2(img, out_letter / out_name)

print(f"Done. Built: {DST}")