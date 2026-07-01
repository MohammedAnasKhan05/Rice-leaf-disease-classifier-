import os
import json
import numpy as np
import kagglehub
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing import image_dataset_from_directory
 
# Config 
NUM_EPOCHS   = 2
BATCH_SIZE   = 32
LR           = 0.001
VAL_SPLIT    = 0.2
IMG_SIZE     = 224
MODEL_PATH   = "rice_disease_model.keras"
CLASSES_PATH = "class_names.json"
 
def train():
    print(f"\n{'='*50}")
    print("  Rice Leaf Disease Classifier — Training (TensorFlow)")
    print(f"  GPUs available: {len(tf.config.list_physical_devices('GPU'))}")
    print(f"{'='*50}\n")
 
    # Download Dataset 
    print("Downloading dataset from Kaggle...")
    dataset_path = kagglehub.dataset_download(
        "nirmalsankalana/rice-leaf-disease-image"
    )
    print(f"Dataset downloaded to: {dataset_path}\n")
 
    # Find correct dataset root
    data_root = dataset_path
    for root, dirs, files in os.walk(dataset_path):
        image_dirs = [
            d for d in dirs
            if any(
                f.lower().endswith((".jpg", ".jpeg", ".png"))
                for f in os.listdir(os.path.join(root, d))
                if os.path.isfile(os.path.join(root, d, f))
            )
        ]
        if len(image_dirs) >= 2:
            data_root = root
            break
 
    print(f"Using data root: {data_root}")
    print(f"   Classes found: {sorted(os.listdir(data_root))}\n")
 
    # Load Datasets ───
    train_ds = image_dataset_from_directory(
        data_root,
        validation_split=VAL_SPLIT,
        subset="training",
        seed=42,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="int"
    )
 
    val_ds = image_dataset_from_directory(
        data_root,
        validation_split=VAL_SPLIT,
        subset="validation",
        seed=42,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="int"
    )
 
    class_names = train_ds.class_names
    num_classes = len(class_names)
 
    print("Dataset Info:")
    print(f"   Classes : {class_names}")
    print(f"   Train batches: {len(train_ds)}")
    print(f"   Val batches  : {len(val_ds)}\n")
 
    # Save class names
    with open(CLASSES_PATH, "w") as f:
        json.dump(class_names, f)
    print(f"Saved class names to {CLASSES_PATH}\n")
 
    # Augmentation + Preprocessing 
    augmentation = keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.2),
    ], name="augmentation")
 
    # MobileNetV2 expects inputs in [-1, 1]
    preprocess = tf.keras.applications.mobilenet_v2.preprocess_input
 
    # Apply augmentation only on training set, cache and prefetch both
    AUTOTUNE = tf.data.AUTOTUNE
 
    train_ds = (
        train_ds
        .map(lambda x, y: (augmentation(x, training=True), y), num_parallel_calls=AUTOTUNE)
        .map(lambda x, y: (preprocess(x), y), num_parallel_calls=AUTOTUNE)
        .cache()
        .prefetch(AUTOTUNE)
    )
 
    val_ds = (
        val_ds
        .map(lambda x, y: (preprocess(x), y), num_parallel_calls=AUTOTUNE)
        .cache()
        .prefetch(AUTOTUNE)
    )
 
    # Build Model 
    print("Loading pretrained MobileNetV2...")
 
    base_model = MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )
 
    # Freeze all layers except the last 3 blocks
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False
 
    trainable = sum(1 for l in base_model.layers if l.trainable)
    frozen    = sum(1 for l in base_model.layers if not l.trainable)
    print(f"   Base model layers: {len(base_model.layers)}")
    print(f"   Trainable layers : {trainable}")
    print(f"   Frozen layers    : {frozen}\n")
 
    # Build full model
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base_model(inputs, training=False) 
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
 
    model = keras.Model(inputs, outputs)
    model.summary(line_length=70)
 
    #Compile 
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
 
    # Callbacks 
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
            verbose=1
        )
    ]
 
    # Train 
    print(f"\nStarting training for up to {NUM_EPOCHS} epochs...\n")
 
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=NUM_EPOCHS,
        callbacks=callbacks
    )
 
    best_val_acc = max(history.history["val_accuracy"])
 
    print(f"\n{'='*50}")
    print("Training Complete!")
    print(f"  Best Val Accuracy : {best_val_acc*100:.2f}%")
    print(f"  Model saved to    : {MODEL_PATH}")
    print(f"  Classes saved to  : {CLASSES_PATH}")
    print(f"{'='*50}\n")
    print("Now run: uvicorn main:app --reload")
 
 
if __name__ == "__main__":
    train()
 