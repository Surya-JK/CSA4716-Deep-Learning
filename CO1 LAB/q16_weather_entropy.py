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


def q16_weather_entropy():
    P = np.array([0.6, 0.3, 0.1])
    conditions = ["Sunny", "Rainy", "Cloudy"]
    print("Entropy:", entropy(P), "bits")

    plt.bar(conditions, P)
    plt.xlabel("Weather Condition")
    plt.ylabel("Probability")
    plt.title("Weather Condition Probabilities")
    plt.show()


if __name__ == '__main__':
    q16_weather_entropy()
