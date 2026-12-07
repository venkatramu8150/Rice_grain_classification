"""
train_quality.py
=================
Trains a CNN that predicts RICE QUALITY GRADE from an image, mirroring the
architecture of train.py (which predicts rice variety).

WHAT YOU NEED
-------------
A labeled dataset organized into one sub-folder per quality grade, e.g.:

    Rice_Quality_Dataset/
        Grade_A/      <- premium: whole, uniform, clean grains
            img001.jpg ...
        Grade_B/      <- good: minor broken grains / slight discoloration
            img201.jpg ...
        Grade_C/      <- low: many broken / discolored / chalky grains
            img401.jpg ...

The folder NAMES become the class labels. You can use any grades you like
(e.g. Premium/Standard/Low, or A/B/C) -- just keep one folder per grade.

HOW TO USE (same flow as your variety model)
---------------------------------------------
1. Train in Google Colab (GPU) because TensorFlow won't install on Python 3.14:
       - Upload/unzip Rice_Quality_Dataset
       - Paste this file into a cell, set DATASET_DIR to its path, and run.
2. Convert the saved .h5 model to ONNX (see the block at the bottom of this file).
3. Download rice_quality.onnx and quality_class_names.txt into this project folder.
4. Restart app.py -- it will auto-detect the quality model and use it instead of
   the built-in heuristic fallback.
"""

import os
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import matplotlib.pyplot as plt

# ==========================================
# Configuration and Hyperparameters
# ==========================================
DATASET_DIR = "Rice_Quality_Dataset"   # one sub-folder per quality grade
BATCH_SIZE = 16
IMG_HEIGHT = 150                        # MUST match app.py (150x150)
IMG_WIDTH = 150
EPOCHS = 15
MODEL_SAVE_PATH = "rice_quality.h5"
CLASS_NAMES_SAVE_PATH = "quality_class_names.txt"
PLOT_SAVE_PATH = "static/quality_accuracy_loss_plot.png"


def create_model(num_classes):
    """Creates and compiles the CNN. Same architecture family as train.py."""
    model = models.Sequential([
        layers.InputLayer(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
        layers.Rescaling(1. / 255),

        layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax'),
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model


def plot_history(history, save_path):
    """Plots and saves training/validation accuracy & loss."""
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy', color='#10b981')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy', color='#3b82f6')
    plt.legend(loc='lower right')
    plt.title('Quality: Training and Validation Accuracy')

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss', color='#ef4444')
    plt.plot(epochs_range, val_loss, label='Validation Loss', color='#f59e0b')
    plt.legend(loc='upper right')
    plt.title('Quality: Training and Validation Loss')

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    print(f"Training plot saved to {save_path}")


def main():
    print(f"Loading quality dataset from: {DATASET_DIR}")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
    )

    class_names = train_ds.class_names
    print(f"Found quality classes: {class_names}")

    # Memory-friendly pipeline (matches train.py approach)
    train_ds = train_ds.shuffle(1000).prefetch(buffer_size=2)
    val_ds = val_ds.prefetch(buffer_size=2)

    num_classes = len(class_names)
    model = create_model(num_classes)
    model.summary()

    checkpoint_callback = ModelCheckpoint(
        filepath=MODEL_SAVE_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1,
    )
    early_stopping_callback = EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1,
    )

    print("Starting quality-model training...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=[checkpoint_callback, early_stopping_callback],
    )

    # Save class names in the order the model outputs them.
    # IMPORTANT: app.py expects best-quality grade FIRST for its labels to read
    # naturally, but the ONNX index mapping always uses THIS exact order, so it
    # stays correct regardless.
    with open(CLASS_NAMES_SAVE_PATH, 'w') as f:
        f.write(','.join(class_names))
    print(f"Saved quality class names to {CLASS_NAMES_SAVE_PATH}: {class_names}")

    plot_history(history, PLOT_SAVE_PATH)
    print("Quality training completed successfully!")


if __name__ == '__main__':
    main()


# ============================================================================
# CONVERT TO ONNX (run these AFTER training, e.g. in a Colab cell)
# ============================================================================
# !pip install tf2onnx
#
# import tensorflow as tf
# model = tf.keras.models.load_model("rice_quality.h5")
# model.export("rice_quality_saved")        # SavedModel format (Keras 3)
#
# !python -m tf2onnx.convert --saved-model rice_quality_saved --output rice_quality.onnx
#
# Then download rice_quality.onnx and quality_class_names.txt into this project.
# app.py will automatically pick them up on the next restart.
# ============================================================================
