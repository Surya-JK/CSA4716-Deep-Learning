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

# Question 1: Student Performance Prediction
# Compare full-batch Gradient Descent with mini-batch SGD.

X, y = make_data(n=600, features=2)
histories = {}

optimizers = {
    "Gradient Descent": keras.optimizers.SGD(learning_rate=0.01),
    "SGD": keras.optimizers.SGD(learning_rate=0.01)
}

for name, optimizer in optimizers.items():
    model = make_model(X.shape[1], optimizer)
    batch_size = len(X) if name == "Gradient Descent" else 32
    result = model.fit(X, y, epochs=60, batch_size=batch_size,
                       validation_split=0.2, verbose=0)
    histories[name + " training"] = np.array(result.history["loss"])
    histories[name + " validation"] = np.array(result.history["val_loss"])
    print(name, "final training loss:", histories[name + " training"][-1])

plot_losses(histories, "Gradient Descent vs SGD - Student Performance")
