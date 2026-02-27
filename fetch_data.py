import os
import sys
import subprocess
import shutil
from dotenv import load_dotenv
from huggingface_hub import list_repo_files, hf_hub_download


def download_hf_dataset(repo_id, local_path, hf_token, force_redownload):
    """Helper to download a Hugging Face dataset to a local path."""
    if force_redownload and os.path.exists(local_path):
        shutil.rmtree(local_path)
        print(f"{local_path} deleted for forced redownload")

    if not os.path.exists(local_path) or force_redownload:
        os.makedirs(local_path, exist_ok=True)
        print(f"Fetching file list from Hugging Face ({repo_id})...")
        files = list(list_repo_files(repo_id=repo_id, repo_type="dataset", token=hf_token))
        print(f"Found {len(files)} files. Starting download...")
        for i, filename in enumerate(files):
            dest = os.path.join(local_path, filename)
            if os.path.exists(dest):
                print(f"[{i+1}/{len(files)}] Skipping {filename} (already exists)")
                continue
            print(f"[{i+1}/{len(files)}] Downloading {filename}")
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=filename, local_dir=local_path, token=hf_token)
        print(f"Download of {repo_id} complete")
    else:
        print(f"{local_path} already exists, skipping Hugging Face download")


def download_raws(force_redownload):
    """
    pip install kaggle huggingface_hub
    Set your kaggle and hugging face api keys in .env
    Importable. Will download datasets from kaggle and hugging face.
    Will delete and redownload Hugging Face datasets only if force_redownload is true,
    otherwise only if data/raw/asl_letters or data/raw/asl_words are missing.
    """
    load_dotenv()
    hf_token = os.getenv("HF_TOKEN")
    data_path = "data/raw"
    asl_letters_path = os.path.join(data_path, "asl_letters")
    asl_words_path = os.path.join(data_path, "asl_words")
    kaggle_dataset_path = os.path.join(data_path, "raiyanm/ml-project-wlasl15")

    # Download Hugging Face datasets
    download_hf_dataset("csc480/asl_letters", asl_letters_path, hf_token, force_redownload)
    download_hf_dataset("csc480/asl_words", asl_words_path, hf_token, force_redownload)

    # Download Kaggle dataset if folder is empty
    os.makedirs(kaggle_dataset_path, exist_ok=True)
    if not os.listdir(kaggle_dataset_path):
        subprocess.run(["kaggle", "datasets", "download", "-d", "raiyanm/ml-project-wlasl15", "-p", kaggle_dataset_path, "--unzip"], check=True)
        print("Download from Kaggle complete")
    else:
        print("Kaggle dataset already exists, skipping download")


if __name__ == "__main__":
    download_raws(False)
