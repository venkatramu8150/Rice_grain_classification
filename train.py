import os
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import matplotlib.pyplot as plt

# ==========================================
# Configuration and Hyperparameters
# ==========================================
DATASET_DIR = "Rice_Image_Dataset" # Adjust this if your folder name is different
BATCH_SIZE = 16
IMG_HEIGHT = 150
IMG_WIDTH = 150
EPOCHS = 15 # You can increase this for better accuracy
MODEL_SAVE_PATH = "rice_classifier.h5"
PLOT_SAVE_PATH = "static/accuracy_loss_plot.png"

def create_model(num_classes):
    """
    Creates and compiles the CNN model architecture.
    """
    model = models.Sequential([
        # Input layer
        layers.InputLayer(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
        
        # Rescaling pixel values to [0, 1]
        layers.Rescaling(1./255),
        
        # 1st Convolutional Block
        layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # 2nd Convolutional Block
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # 3rd Convolutional Block
        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Flatten and Dense layers
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5), # Dropout to prevent overfitting
        layers.Dense(num_classes, activation='softmax') # Softmax for multi-class classification
    ])

    # Compile the model
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    
    return model

def plot_history(history, save_path):
    """
    Plots the training and validation accuracy/loss and saves it to a file.
    """
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    
    epochs_range = range(len(acc))
    
    plt.figure(figsize=(12, 6))
    
    # Plot Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy', color='emerald' if False else '#10b981') # Emerald green
    plt.plot(epochs_range, val_acc, label='Validation Accuracy', color='#3b82f6') # Blue
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')
    
    # Plot Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss', color='#ef4444') # Red
    plt.plot(epochs_range, val_loss, label='Validation Loss', color='#f59e0b') # Orange
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')
    
    # Ensure static directory exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    print(f"Training plot saved to {save_path}")

def main():
    print(f"Loading dataset from: {DATASET_DIR}")
    
    # Load Training Dataset (80%)
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE
    )

    # Load Validation Dataset (20%)
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE
    )

    # Get class names and print them
    class_names = train_ds.class_names
    print(f"Found classes: {class_names}")

    # Data Augmentation removed to prevent severe memory leaks in Google Colab RAM.
    # The dataset is large enough (75,000 images) that it will train accurately without it.

    # Optimize dataset performance using prefetching with strict memory limits (prevent OOM crashes)
    # Instead of AUTOTUNE, we explicitly limit the buffer size to 2 batches to save RAM.
    train_ds = train_ds.shuffle(1000).prefetch(buffer_size=2)
    val_ds = val_ds.prefetch(buffer_size=2)

    # Build model
    num_classes = len(class_names)
    model = create_model(num_classes)
    model.summary()

    # Define Callbacks
    # 1. ModelCheckpoint: Saves the model with the best validation accuracy
    checkpoint_callback = ModelCheckpoint(
        filepath=MODEL_SAVE_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
    
    # 2. EarlyStopping: Stops training if validation loss doesn't improve for 5 epochs
    early_stopping_callback = EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    )

    print("Starting training...")
    # Train the model
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=[checkpoint_callback, early_stopping_callback]
    )

    # Save class names for the inference script (optional but good practice)
    with open('class_names.txt', 'w') as f:
        f.write(','.join(class_names))

    # Generate and save the accuracy/loss plots
    plot_history(history, PLOT_SAVE_PATH)
    print("Training completed successfully!")

if __name__ == '__main__':
    main()
