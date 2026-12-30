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


def q11_binomial_distribution():
    n = 20
    p = 0.1
    probability = binom.pmf(3, n, p)
    print("P(X = 3):", probability)

    x = np.arange(0, 21)
    y = binom.pmf(x, n, p)
    plt.bar(x, y)
    plt.xlabel("Number of Defective Components")
    plt.ylabel("Probability")
    plt.title("Binomial Distribution")
    plt.show()


if __name__ == '__main__':
    q11_binomial_distribution()
