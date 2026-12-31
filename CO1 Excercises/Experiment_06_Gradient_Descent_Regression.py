import numpy as np
import matplotlib.pyplot as plt

# Sample data: y = 2x + 1 with small noise
np.random.seed(1)
X = np.arange(1, 11, dtype=float)
y = 2 * X + 1 + np.random.normal(0, 1, len(X))

weight = 0.0
bias = 0.0
learning_rate = 0.01
iterations = 500
loss_history = []

n = len(X)
for i in range(iterations):
    predictions = weight * X + bias
    errors = predictions - y
    loss = np.mean(errors ** 2)
    loss_history.append(loss)

    dw = (2 / n) * np.sum(errors * X)
    db = (2 / n) * np.sum(errors)
    weight -= learning_rate * dw
    bias -= learning_rate * db

print("Final weight:", weight)
print("Final bias:", bias)
print("Final loss:", loss_history[-1])

plt.plot(loss_history)
plt.xlabel("Iteration")
plt.ylabel("Mean Squared Error")
plt.title("Loss Reduction during Gradient Descent")
plt.show()
