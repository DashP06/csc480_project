import os
import sys
import subprocess
import shutil
from dotenv import load_dotenv
from huggingface_hub import list_repo_files, hf_hub_download

def download_raws(force_redownload):
    """
    pip install kaggle huggingface_hub
    Set your kaggle and hugging face api keys in .env
    Importable. Will download datasets from kaggle and hugging face.
    Will delete and redownload Hugging Face dataset only if force_redownload is true,
    otherwise only if data/raw/asl_letters is missing.
    """
    load_dotenv()
    hf_token = os.getenv("HF_TOKEN")
    data_path = "data/raw"
    asl_letters_path = os.path.join(data_path, "asl_letters")
    kaggle_dataset_path = os.path.join(data_path, "raiyanm/ml-project-wlasl15")

    # Force redownload of Hugging Face ASL letters only
    if force_redownload and os.path.exists(asl_letters_path):
        shutil.rmtree(asl_letters_path)
        print("data/raw/asl_letters deleted for forced redownload")

    # Download Hugging Face ASL letters if missing or forced
    if not os.path.exists(asl_letters_path) or force_redownload:
        os.makedirs(asl_letters_path, exist_ok=True)
        print("Fetching file list from Hugging Face...")
        files = list(list_repo_files(
            repo_id="csc480/asl_letters",
            repo_type="dataset",
            token=hf_token
        ))
        print(f"Found {len(files)} files. Starting download...")
        for i, filename in enumerate(files):
            dest = os.path.join(asl_letters_path, filename)
            if os.path.exists(dest):
                print(f"[{i+1}/{len(files)}] Skipping {filename} (already exists)")
                continue
            print(f"[{i+1}/{len(files)}] Downloading {filename}")
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            hf_hub_download(
                repo_id="csc480/asl_letters",
                repo_type="dataset",
                filename=filename,
                local_dir=asl_letters_path,
                token=hf_token
            )
        print("Download from Hugging Face complete")
    else:
        print("ASL letters already exist, skipping Hugging Face download")

    # Download Kaggle dataset if folder is empty
    os.makedirs(kaggle_dataset_path, exist_ok=True)
    if not os.listdir(kaggle_dataset_path):
        subprocess.run([
            "kaggle", "datasets", "download",
            "-d", "raiyanm/ml-project-wlasl15",
            "-p", kaggle_dataset_path,
            "--unzip"
        ], check=True)
        print("Download from Kaggle complete")
    else:
        print("Kaggle dataset already exists, skipping download")


if __name__ == "__main__":
    download_raws(False)
