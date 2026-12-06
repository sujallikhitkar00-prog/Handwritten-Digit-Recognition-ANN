from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score

Path("model").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)
Path("static/results").mkdir(parents=True, exist_ok=True)

# MNIST: 60,000 training and 10,000 test grayscale images.
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
x_train = x_train.reshape(-1, 784)
x_test = x_test.reshape(-1, 784)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(784,)),
    tf.keras.layers.Dense(256, activation="relu"),
    tf.keras.layers.Dropout(0.20),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.15),
    tf.keras.layers.Dense(10, activation="softmax")
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)
]
history = model.fit(
    x_train, y_train, epochs=15, batch_size=128,
    validation_split=0.1, callbacks=callbacks, verbose=1
)
loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
model.save("model/ann_model.keras")

plt.figure()
plt.plot(history.history["accuracy"], label="Training accuracy")
plt.plot(history.history["val_accuracy"], label="Validation accuracy")
plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.title("ANN Training Accuracy")
plt.legend(); plt.tight_layout(); plt.savefig("results/accuracy.png", dpi=150); plt.savefig("static/results/accuracy.png", dpi=150); plt.close()

cm = confusion_matrix(y_test, pred)
disp = ConfusionMatrixDisplay(cm, display_labels=range(10))
fig, ax = plt.subplots(figsize=(8, 8))
disp.plot(ax=ax, cmap="Blues", colorbar=False)
plt.title("MNIST Test Confusion Matrix"); plt.tight_layout()
plt.savefig("results/confusion_matrix.png", dpi=150); plt.savefig("static/results/confusion_matrix.png", dpi=150); plt.close()

wrong = np.where(pred != y_test)[0][:25]
fig, axes = plt.subplots(5, 5, figsize=(8, 8))
for ax, idx in zip(axes.flat, wrong):
    ax.imshow(x_test[idx].reshape(28, 28), cmap="gray")
    ax.set_title(f"True:{y_test[idx]} Pred:{pred[idx]}")
    ax.axis("off")
for ax in axes.flat[len(wrong):]: ax.axis("off")
plt.tight_layout(); plt.savefig("results/misclassified.png", dpi=150); plt.savefig("static/results/misclassified.png", dpi=150); plt.close()

metrics = {"test_accuracy": round(float(accuracy) * 100, 2),
           "test_loss": round(float(loss), 4),
           "test_samples": int(len(y_test)),
           "epochs_trained": len(history.history["accuracy"])}
Path("results/metrics.json").write_text(json.dumps(metrics, indent=2))
print("\\nTraining complete!")
print(f"Test accuracy: {metrics['test_accuracy']}%")
print("Saved model to model/ann_model.keras and reports to results/")
