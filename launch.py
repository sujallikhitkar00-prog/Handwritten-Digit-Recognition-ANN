from pathlib import Path
import subprocess
import sys
import os

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

model = ROOT / "model" / "ann_model.keras"
metrics = ROOT / "results" / "metrics.json"

def run_training():
    print("\n[1/2] Training ANN on MNIST. This may take a few minutes the first time...\n", flush=True)
    result = subprocess.run([sys.executable, "train.py"], cwd=ROOT)
    if result.returncode != 0:
        raise SystemExit("\nTraining failed. Read the error above, then check requirements.txt and Python version.")
    if not model.exists():
        raise SystemExit("Training finished but model/ann_model.keras was not created.")

if not model.exists() or not metrics.exists():
    run_training()
else:
    print("[1/2] Existing trained model found. Skipping training.", flush=True)

print("\n[2/2] Starting DigitRecognizer web server...", flush=True)
print("Open this address in your browser: http://127.0.0.1:5000", flush=True)
print("Keep this terminal open while using the website. Press Ctrl+C to stop.\n", flush=True)

from app import app
app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)
