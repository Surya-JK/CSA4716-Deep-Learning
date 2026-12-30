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

# Question 3: Handwritten Digit Classification
# Use the built-in MNIST dataset and compare SGD with Momentum.

(X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0
X_train = X_train.reshape(-1, 784)
X_test = X_test.reshape(-1, 784)

def digit_model(optimizer):
    model = keras.Sequential([
        layers.Input(shape=(784,)),
        layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax")
    ])
    model.compile(optimizer=optimizer,
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model

histories = {}
optimizers = {
    "SGD": keras.optimizers.SGD(learning_rate=0.01),
    "Momentum": keras.optimizers.SGD(learning_rate=0.01, momentum=0.9)
}

for name, optimizer in optimizers.items():
    model = digit_model(optimizer)
    result = model.fit(X_train, y_train, epochs=8, batch_size=128,
                       validation_data=(X_test, y_test), verbose=0)
    histories[name + " training"] = np.array(result.history["loss"])
    histories[name + " validation"] = np.array(result.history["val_loss"])
    print(name, "test accuracy:", model.evaluate(X_test, y_test, verbose=0)[1])

plot_losses(histories, "SGD vs Momentum - MNIST Digit Classification")
