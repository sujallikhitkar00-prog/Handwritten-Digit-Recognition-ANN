from flask import Flask, render_template, request, jsonify
from pathlib import Path
import base64, io, json
import numpy as np
from PIL import Image, ImageOps, ImageFilter
import tensorflow as tf

app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "ann_model.keras"
_model = None

def get_model():
    global _model
    if _model is None and MODEL_PATH.exists():
        _model = tf.keras.models.load_model(MODEL_PATH)
    return _model

def prepare_image(data_url):
    raw = base64.b64decode(data_url.split(",", 1)[1])
    img = Image.open(io.BytesIO(raw)).convert("L")
    # Canvas is black ink on white; MNIST is white ink on black.
    img = ImageOps.invert(img)
    # Crop to the ink and center it on a square canvas.
    arr = np.array(img)
    ys, xs = np.where(arr > 25)
    if len(xs):
        crop = img.crop((max(0, xs.min()-8), max(0, ys.min()-8),
                         min(img.width, xs.max()+9), min(img.height, ys.max()+9)))
        crop.thumbnail((20, 20))
        canvas = Image.new("L", (28, 28), 0)
        canvas.paste(crop, ((28-crop.width)//2, (28-crop.height)//2))
        img = canvas.filter(ImageFilter.GaussianBlur(0.35))
    else:
        img = Image.new("L", (28, 28), 0)
    return np.asarray(img, dtype="float32").reshape(1, 784) / 255.0

@app.route("/")
def home():
    metrics = {}
    path = BASE_DIR / "results" / "metrics.json"
    if path.exists():
        metrics = json.loads(path.read_text())
    return render_template("index.html", metrics=metrics,
                           static_report_exists=(BASE_DIR / "static" / "results" / "accuracy.png").exists())

@app.route("/predict", methods=["POST"])
def predict():
    model = get_model()
    if model is None:
        return jsonify({"error": "Model not found. Run `python train.py` first."}), 503
    payload = request.get_json(silent=True) or {}
    if not payload.get("image"):
        return jsonify({"error": "Please draw a digit first."}), 400
    x = prepare_image(payload["image"])
    probs = model.predict(x, verbose=0)[0]
    order = np.argsort(probs)[::-1]
    return jsonify({
        "digit": int(order[0]),
        "confidence": round(float(probs[order[0]]) * 100, 2),
        "probabilities": [round(float(v) * 100, 2) for v in probs],
        "top": [{"digit": int(i), "confidence": round(float(probs[i])*100, 2)} for i in order[:3]]
    })

@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_ready": MODEL_PATH.exists()})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)
