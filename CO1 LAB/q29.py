import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Reproducible results
np.random.seed(42)
tf.random.set_seed(42)

def make_data(n=600, features=2):
    X = np.random.randn(n, features).astype("float32")
    weights = np.arange(1, features + 1, dtype="float32")
    y = (X @ weights + 0.5 * np.sin(X[:, 0]) +
         np.random.normal(0, 0.25, n)).astype("float32")
    return X, y

def make_model(input_dim, optimizer):
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(16, activation="relu"),
        layers.Dense(8, activation="relu"),
        layers.Dense(1)
    ])
    model.compile(optimizer=optimizer, loss="mse")
    return model

def plot_losses(histories, title):
    plt.figure(figsize=(8, 5))
    for label, history in histories.items():
        plt.plot(np.array(history), label=label)
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# Question 4: Disease Risk Classification
# Synthetic binary classification data; compare SGD and Adam.

X = np.random.randn(800, 4).astype("float32")
score = 1.2 * X[:, 0] - 0.8 * X[:, 1] + 0.5 * X[:, 2]
probability = 1 / (1 + np.exp(-score))
y = (probability > 0.5).astype("float32")

def classifier(optimizer):
    model = keras.Sequential([
        layers.Input(shape=(4,)),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer=optimizer, loss="binary_crossentropy",
                  metrics=["accuracy"])
    return model

histories = {}
optimizers = {
    "Gradient Descent (full batch)": keras.optimizers.SGD(learning_rate=0.05),
    "Adam": keras.optimizers.Adam(learning_rate=0.001)
}

for name, optimizer in optimizers.items():
    model = classifier(optimizer)
    batch_size = len(X) if "full batch" in name else 32
    result = model.fit(X, y, epochs=50, batch_size=batch_size,
                       validation_split=0.2, verbose=0)
    histories[name + " training"] = np.array(result.history["loss"])
    histories[name + " validation"] = np.array(result.history["val_loss"])
    print(name, "final training loss:", histories[name + " training"][-1])

plot_losses(histories, "Gradient Descent vs Adam - Disease Risk")
