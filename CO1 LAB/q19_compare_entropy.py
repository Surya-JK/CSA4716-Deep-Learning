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


def q19_compare_entropy():
    P = np.array([0.9, 0.1])
    Q = np.array([0.5, 0.5])
    e1 = entropy(P)
    e2 = entropy(Q)
    print("Entropy of P:", e1, "bits")
    print("Entropy of Q:", e2, "bits")
    print("Greater uncertainty:", "Q" if e2 > e1 else "P")

    plt.bar(["P = [0.9, 0.1]", "Q = [0.5, 0.5]"], [e1, e2])
    plt.ylabel("Entropy (bits)")
    plt.title("Entropy Comparison")
    plt.show()


if __name__ == '__main__':
    q19_compare_entropy()
