import math
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binom, norm, poisson
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.metrics import mean_squared_error
from sklearn.datasets import make_regression


def entropy(P):
    P = np.asarray(P, dtype=float)
    P = P[P > 0]
    return -np.sum(P * np.log2(P))


def cross_entropy(Y, P):
    Y = np.asarray(Y, dtype=float)
    P = np.asarray(P, dtype=float)
    P = np.clip(P, 1e-12, 1.0)
    return -np.sum(Y * np.log(P))


def kl_divergence(P, Q):
    P = np.asarray(P, dtype=float)
    Q = np.asarray(Q, dtype=float)
    P = np.clip(P, 1e-12, 1.0)
    Q = np.clip(Q, 1e-12, 1.0)
    return np.sum(P * np.log2(P / Q))


def q17_cross_entropy_three_classes():
    Y = np.array([1, 0, 0])
    P = np.array([0.7, 0.2, 0.1])
    loss = cross_entropy(Y, P)
    print("Cross-entropy loss:", loss)

    x = np.arange(3)
    width = 0.35
    plt.bar(x - width / 2, Y, width, label="Actual")
    plt.bar(x + width / 2, P, width, label="Predicted")
    plt.xticks(x, ["Cat", "Dog", "Bird"])
    plt.ylabel("Probability")
    plt.title("Actual vs Predicted Probabilities")
    plt.legend()
    plt.show()


if __name__ == '__main__':
    q17_cross_entropy_three_classes()
