# Handwritten Digit Recognition Using ANN

A full-stack Flask application that lets a user draw a digit with a mouse/touchscreen and predicts it using a fully connected Artificial Neural Network trained on MNIST.

## Features
- Mouse/touch drawing canvas and image upload
- 28×28 grayscale preprocessing and pixel normalization (0–1)
- Fully connected ANN with ReLU hidden layers and Softmax output
- Prediction confidence for all 10 classes
- Test accuracy/loss, training accuracy plot, confusion matrix and misclassified examples

## Setup (Windows)
Use Python 3.10 or 3.11 in a virtual environment.

```bash
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 1. Train the ANN
```bash
python train.py
```
The first run downloads MNIST from the Keras dataset service. Training saves `model/ann_model.keras` and evaluation reports under `results/`.

## 2. Run the website
```bash
python app.py
```
Open http://127.0.0.1:5000 in your browser.

## ANN architecture
Input: 784 normalized pixels → Dense(256, ReLU) → Dropout(0.20) → Dense(128, ReLU) → Dropout(0.15) → Dense(10, Softmax).

Loss: sparse categorical cross-entropy. Optimizer: Adam. Evaluation: held-out MNIST test set (10,000 images).

## Notes
- Run training once before using Predict.
- Report the test accuracy printed by your own training run; do not claim an unmeasured accuracy.
- For best predictions, draw one large digit centered in the canvas.


## Easiest way to start (Windows)
1. Extract the ZIP fully.
2. Open the extracted project folder in VS Code.
3. Open Terminal in the folder containing `launch.py`.
4. Run `python -m pip install -r requirements.txt` once.
5. Run `python launch.py`.
6. Keep the terminal open and open `http://127.0.0.1:5000` in Chrome or Edge.

`launch.py` trains the model only if the saved model or metrics are missing, then starts Flask on port 5000 without the debug reloader. Do not close the terminal while using the website. Press Ctrl+C to stop it.

If port 5000 is already in use, close the other Flask/Python server first, then run `python launch.py` again.
