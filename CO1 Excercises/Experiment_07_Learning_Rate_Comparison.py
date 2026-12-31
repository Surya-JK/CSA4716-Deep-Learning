import numpy as np
import matplotlib.pyplot as plt

np.random.seed(2)
X = np.arange(1, 11, dtype=float)
y = 3 * X + 2 + np.random.normal(0, 1, len(X))

def train(lr, iterations=100):
    w, b = 0.0, 0.0
    losses = []
    n = len(X)
    for _ in range(iterations):
        error = w * X + b - y
        loss = np.mean(error ** 2)
        losses.append(loss)
        dw = (2 / n) * np.sum(error * X)
        db = (2 / n) * np.sum(error)
        w -= lr * dw
        b -= lr * db
        if not np.isfinite(w + b) or loss > 1e10:
            break
    return w, b, losses

learning_rates = [0.001, 0.01, 0.05, 0.2]
plt.figure(figsize=(8, 5))
for lr in learning_rates:
    w, b, losses = train(lr)
    plt.plot(range(1, len(losses) + 1), losses, label=f"LR={lr}")
    print(f"Learning rate {lr}: weight={w:.4f}, bias={b:.4f}, "
          f"last loss={losses[-1]:.4f}")
plt.xlabel("Iteration")
plt.ylabel("Mean Squared Error")
plt.title("Convergence for Different Learning Rates")
plt.legend()
plt.yscale("log")
plt.show()

print("\nSmall learning rates converge slowly. A suitable rate converges faster.")
print("An excessively large rate may overshoot or cause divergence.")
