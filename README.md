# csc480_project

**Project Dashboard:**  
[https://github.com/users/DashP06/projects/2](https://github.com/users/DashP06/projects/2)

**Hugging Face:**  
[https://huggingface.co/csc480](https://huggingface.co/csc480)  
[Click this to accept invite](https://huggingface.co/organizations/csc480/share/xfyFJVXEStvkuwspMWyqKsWJhuJrinWHEM)  

**Kaggle Dataset:**  
[https://www.kaggle.com/datasets/hossammbalaha/asl-20-words-dataset-v1/data](https://www.kaggle.com/datasets/hossammbalaha/asl-20-words-dataset-v1/data)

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

* The script may take a few seconds to start.
* On the first run, you may need to grant camera permissions and then run it again.
* Follow the prompts in the terminal and the video window that appears.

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

* Enter `y` if you are happy with the images.
* Enter `n` to skip uploading, the dataset will remain stored locally.

> The video window **won’t close automatically** after the last letter.
> Do not close it; go to the terminal to confirm the upload. Pressing `q` early may prevent the upload.

---

### Notes

* Once the dataset has been successfully uploaded (verify in the organization), it is safe to delete the local copy.
* Local datasets are stored in timestamped folders (e.g., `dash_20260211_153000`) to avoid overwriting previous runs.
