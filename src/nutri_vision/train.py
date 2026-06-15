"""Treina a CNN no dataset sintético e salva modelo + gráficos de avaliação."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from tensorflow import keras

from nutri_vision.data.classes import CLASSES, NUM_CLASSES
from nutri_vision.data.synth import generate_dataset
from nutri_vision.model.cnn import build_model

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
EVAL = ROOT / "docs" / "evaluation"


def _confusion(y_true, y_pred, n):
    m = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[t, p] += 1
    return m


def main(n_per_class: int = 2000, seed: int = 42):
    ARTIFACTS.mkdir(exist_ok=True)
    EVAL.mkdir(parents=True, exist_ok=True)

    X, y = generate_dataset(n_per_class=n_per_class, seed=seed)
    # Split estratificado simples por embaralhamento determinístico
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]
    cut = int(0.8 * len(X))
    Xtr, ytr, Xval, yval = X[:cut], y[:cut], X[cut:], y[cut:]

    model = build_model(NUM_CLASSES)
    model.summary()
    history = model.fit(
        Xtr, ytr, validation_data=(Xval, yval),
        epochs=30, batch_size=256,
        callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)],
        verbose=2,
    )

    # Salvar modelo + classes
    model.save(ARTIFACTS / "model.keras")
    (ARTIFACTS / "classes.json").write_text(json.dumps(CLASSES))

    # Curvas de treino
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(history.history["loss"], label="train")
    ax[0].plot(history.history["val_loss"], label="val")
    ax[0].set_title("Loss"); ax[0].legend()
    ax[1].plot(history.history["accuracy"], label="train")
    ax[1].plot(history.history["val_accuracy"], label="val")
    ax[1].set_title("Accuracy"); ax[1].legend()
    fig.savefig(EVAL / "training_curves.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Matriz de confusão no val set
    y_pred = model.predict(Xval).argmax(axis=1)
    y_true = yval.argmax(axis=1)
    cm = _confusion(y_true, y_pred, NUM_CLASSES)
    acc = (y_pred == y_true).mean()
    plt.figure(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=CLASSES, yticklabels=CLASSES, cmap="Blues")
    plt.title(f"Matriz de confusão (val acc={acc:.4f})")
    plt.ylabel("Real"); plt.xlabel("Predito")
    plt.savefig(EVAL / "confusion_matrix.png", dpi=120, bbox_inches="tight")
    plt.close()

    print(f"\nVal accuracy: {acc:.4f}")
    print(f"Modelo salvo em {ARTIFACTS / 'model.keras'}")


if __name__ == "__main__":
    main()
