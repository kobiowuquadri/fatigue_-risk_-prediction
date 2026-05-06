"""
STEP 4: Neural Network Training (with Class Weights)
"""

import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.utils.class_weight import compute_class_weight
from pathlib import Path

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

X_train = np.load("outputs/X_train.npy")
y_train = np.load("outputs/y_train.npy")

X_val = np.load("outputs/X_val.npy")
y_val = np.load("outputs/y_val.npy")

print("Data loaded:")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_val:", X_val.shape)
print("y_val:", y_val.shape)

num_classes = len(np.unique(y_train))
print("Number of classes:", num_classes)

###### --------------------------------------------------
# Building my Neural Network
###### --------------------------------------------------
model = keras.Sequential([
    layers.Dense(128, activation="relu", input_shape=(X_train.shape[1],)),
    layers.Dropout(0.3),

    layers.Dense(64, activation="relu"),
    layers.Dropout(0.2),

    layers.Dense(32, activation="relu"),

    layers.Dense(num_classes, activation="softmax")
])

###### --------------------------------------------------
# Compile model
###### --------------------------------------------------
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

###### --------------------------------------------------
# Compute class weights this is essential
###### --------------------------------------------------
classes = np.unique(y_train)
weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weight = {int(c): float(w) for c, w in zip(classes, weights)}
print("Class weights:", class_weight)

####### --------------------------------------------------
# Early stopping 
####### --------------------------------------------------
early_stop = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

####### --------------------------------------------------
# Train model
###### --------------------------------------------------
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=64,
    callbacks=[early_stop],
    class_weight=class_weight,
    verbose=1
)

####### --------------------------------------------------
# Save trained model
####### --------------------------------------------------
model.save("outputs/fatigue_model.keras")
print(" Model saved to outputs/fatigue_model.keras")

####### --------------------------------------------------
# Plot training history
####### --------------------------------------------------
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.title("Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Val Accuracy")
plt.title("Accuracy Curve")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.tight_layout()
plt.savefig("outputs/training_curves.png", dpi=120)
plt.close()

print(" Training curves saved to outputs/training_curves.png")
print(" STEP 4 COMPLETE!")