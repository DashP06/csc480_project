# csc480_project
Project Dashboard
https://github.com/users/DashP06/projects/2
Hugging face
https://huggingface.co/csc480

## ASL letter dataset instructions

Since we are unable to find an asl letter dataset online that meets our criteria
we will capture our own images. This is seperate from the rest of the project,
once we have enough data we can download it from the online hub and don't need to
do this again.

Join the hugging face organization
https://huggingface.co/organizations/csc480/share/xfyFJVXEStvkuwspMWyqKsWJhuJrinWHEM

Create account
Click on your profile icon in top right
Click "access tokens"
Click "+ Create new token"
Create token type "write"
Copy token value

Create .env file (if it doesn't already exist):
    cp .env.example .env

paste token after the equals sign in HF_TOKEN=

Packages (may differ if not on mac):
    python3 -m venv .venv
    source .venv/bin/activate
    pip install opencv-python
    pip install huggingface_hub
    pip install python-dotenv

Run auto_asl_dataset.py. It may take a few seconds to start. 
On the first try you may need to grant camera permissions and then run it again.

Follow the prompts in the terminal and the new window that pops up

Instructions:
  1. Position yourself so your head, shoulders, and hands are visible
  2. When a letter appears, make that sign
  3. Hold the sign and vary position slightly (tilt, rotate, move)
  4. The script will auto-capture images
  5. Press 'q' at any time to quit
  6. Try to keep lighting and background consistent within one instance of the program across the different letters.
  7. If you would like, you can run this program several times with different background and lighting.

The terminal will confirm that you want to upload the files to the online dataset. 
Enter y if you are happy with the images.

The window won't close automatically after the last letter. Go to the terminal without closing the window to upload the files. Pressing q early may not upload the files properly.

Once you are sure the dataset has been uploaded (check the organization if unsure)
it is ok to delete the local copy.
