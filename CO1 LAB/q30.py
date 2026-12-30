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

# Question 5: Optimizer Comparison for Sales Forecasting
# Compare Gradient Descent, SGD, Momentum and Adam on the same dataset.

X, y = make_data(n=900, features=3)
X_train, X_val = X[:720], X[720:]
y_train, y_val = y[:720], y[720:]

optimizers = {
    "Gradient Descent": keras.optimizers.SGD(learning_rate=0.01),
    "SGD": keras.optimizers.SGD(learning_rate=0.01),
    "Momentum": keras.optimizers.SGD(learning_rate=0.01, momentum=0.9),
    "Adam": keras.optimizers.Adam(learning_rate=0.001)
}

histories = {}
results = []

for name, optimizer in optimizers.items():
    model = make_model(X.shape[1], optimizer)
    batch_size = len(X_train) if name == "Gradient Descent" else 32
    result = model.fit(X_train, y_train, epochs=60,
                       batch_size=batch_size,
                       validation_data=(X_val, y_val), verbose=0)
    train_loss = np.array(result.history["loss"])
    val_loss = np.array(result.history["val_loss"])
    histories[name + " training"] = train_loss
    histories[name + " validation"] = val_loss
    results.append((name, train_loss[-1], val_loss[-1]))
    print(f"{name}: training loss = {train_loss[-1]:.5f}, "
          f"validation loss = {val_loss[-1]:.5f}")

plot_losses(histories, "Four Optimizers - Sales Forecasting")

best = min(results, key=lambda item: item[2])
print("\nBest optimizer by final validation loss:", best[0])
