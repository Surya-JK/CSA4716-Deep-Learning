import numpy as np
import matplotlib.pyplot as plt

np.random.seed(10)
# Generate 1,000 observations from a normal distribution
data = np.random.normal(loc=50, scale=10, size=1000)

# Define events
event_A = data > 60
event_B = data < 40
event_C = (data >= 40) & (data <= 60)

print("P(X > 60) =", np.mean(event_A))
print("P(X < 40) =", np.mean(event_B))
print("P(40 <= X <= 60) =", np.mean(event_C))
print("P(X > 60 and X < 40) =", np.mean(event_A & event_B))
print("P(X > 60 or X < 40) =", np.mean(event_A | event_B))

plt.hist(data, bins=30, density=True, edgecolor="black", alpha=0.7)
plt.axvline(60, linestyle="--", label="60")
plt.axvline(40, linestyle="--", label="40")
plt.xlabel("Value")
plt.ylabel("Probability density")
plt.title("Generated Data Distribution")
plt.legend()
plt.show()
