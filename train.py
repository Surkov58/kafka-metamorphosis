"""Train a small convolutional neural network (CNN) on the spectrograms.

The network is a small LeNet-5 style CNN (see NESI_deep, chapter 2):
three blocks of convolution + max pooling find patterns in the picture,
then fully connected layers decide which species it is.

The weights are adapted by backpropagation (Adam optimiser) to make
the cross-entropy loss on the TRAINING set as small as possible.
The VALIDATION set is only used to watch for overfitting and to stop
training at the right moment. The TEST set is not used here at all.

Output: data/models/kafka_cnn.keras and data/figures/training_history.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import keras
from keras import layers

DATA_FILE = Path("data/processed/dataset.npz")
MODEL_DIR = Path("data/models")
FIG_DIR = Path("data/figures")

SEED = 42
EPOCHS = 50           # maximum number of passes over the training data
BATCH_SIZE = 32       # weights are updated after every 32 pictures
LEARNING_RATE = 0.001
PATIENCE = 8          # stop if validation loss does not improve for 8 epochs


def build_model(input_shape, n_classes):
    """Build the CNN. Returns a compiled Keras model."""
    model = keras.Sequential([
        keras.Input(shape=input_shape),

        # Block 1: 16 filters 3x3 look for small patterns (edges, short tones)
        layers.Conv2D(16, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),

        # Block 2: 32 filters combine them into bigger shapes
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),

        # Block 3: 64 filters find whole call shapes
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),

        # Classifier: a small multilayer perceptron
        layers.Flatten(),
        layers.Dropout(0.5),          # switch off half of the inputs while training
        layers.Dense(64, activation="relu"),
        layers.Dense(n_classes, activation="softmax"),  # one probability per species
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_history(history):
    """Save the loss and accuracy curves (for the presentation)."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))

    ax_loss.plot(history.history["loss"], label="train")
    ax_loss.plot(history.history["val_loss"], label="validation")
    ax_loss.set_title("Loss (cross-entropy)")
    ax_loss.set_xlabel("epoch")
    ax_loss.legend()

    ax_acc.plot(history.history["accuracy"], label="train")
    ax_acc.plot(history.history["val_accuracy"], label="validation")
    ax_acc.set_title("Accuracy")
    ax_acc.set_xlabel("epoch")
    ax_acc.legend()

    fig.tight_layout()
    fig.savefig(FIG_DIR / "training_history.png", dpi=120)
    plt.close(fig)


def main():
    keras.utils.set_random_seed(SEED)   # same result every run

    data = np.load(DATA_FILE)
    classes = list(data["classes"])
    # Keras wants pictures with a channel axis: (64, 130) -> (64, 130, 1)
    X_train = data["X_train"][..., np.newaxis]
    X_val = data["X_val"][..., np.newaxis]
    y_train, y_val = data["y_train"], data["y_val"]
    print(f"classes: {classes}")
    print(f"train: {X_train.shape}, validation: {X_val.shape}")

    model = build_model(X_train.shape[1:], len(classes))
    model.summary()

    # Stop when validation loss stops improving and keep the best weights.
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=PATIENCE, restore_best_weights=True)

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stop],
        verbose=2,
    )

    best = int(np.argmin(history.history["val_loss"]))
    print(f"best epoch: {best + 1}, "
          f"train accuracy {history.history['accuracy'][best]:.3f}, "
          f"validation accuracy {history.history['val_accuracy'][best]:.3f}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_DIR / "kafka_cnn.keras")
    print(f"Saved {MODEL_DIR / 'kafka_cnn.keras'}")

    plot_history(history)
    print(f"Saved {FIG_DIR / 'training_history.png'}")


if __name__ == "__main__":
    main()
