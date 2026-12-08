# HandTalk — final Streamlit deployment

Upload these four files to the ROOT of the GitHub repository:
- app.py
- requirements.txt
- runtime.txt
- packages.txt

Important deployment fixes:
- runtime.txt selects Python 3.12, supported by MediaPipe 0.10.21.
- packages.txt installs Linux libraries libGL and libglib required by OpenCV.
- requirements.txt pins a compatible set of Python packages.

In Streamlit Community Cloud:
1. Commit all four files to the repository root.
2. Main file path: app.py
3. Reboot/redeploy the app so the environment is rebuilt.
4. Open the HTTPS app and press START; allow camera permission.

If an old Python 3.14 environment remains, delete/recreate the Streamlit app after committing runtime.txt, or use the app's settings to reboot and rebuild its environment.

This app is a small rule-based static-pose demonstration, not a full sign-language translator. Syntax is checked, but cloud deployment and camera operation must be verified on the user's app.
