# FSL Studio 5

Filipino Sign Language thesis prototype for Windows. The application recognizes 105 isolated signs, plays Filipino audio prompts and lets users practice or log separate test attempts. Translation requires a pause between words.

## Run locally

Use Python 3.13 on Windows. From the repository folder, run these commands in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy mediapipe opencv-python
.\.venv\Scripts\python.exe app.py
```

The app opens in your browser. Use one tab and keep the terminal open. Camera access starts when you enable it. To check the bundled model without using the camera, run `.\.venv\Scripts\python.exe -B verify.py`.

## Testing and privacy

Choose a word in **Sign library** and enable **Test mode** in **Practice**. Test results, saved hand coordinates and the personalized classifier stay in the local `personal` folder. Back up that folder separately and keep it out of public commits.

The base model correctly accepted 386 of 423 held-out source clips, declined 27 and misclassified 10. These development results do not establish accuracy for new signers or Raspberry Pi performance. See the [per-sign results](research/per-sign.csv), [test sheet](Test%20Sheet.pdf) and [usage guide](START%20HERE.txt).

## Sources

Reference videos and derived landmarks come from Isaiah Jassen Tupal, [FSL-105 v2](https://doi.org/10.17632/48y2y99mb9.2), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include selection, muted video transcoding, landmark extraction, augmentation and Filipino prompts. The guide credits the MediaPipe hand model and synthesized audio.
