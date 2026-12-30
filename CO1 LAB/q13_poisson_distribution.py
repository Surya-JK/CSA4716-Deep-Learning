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


def q13_poisson_distribution():
    rate = 4
    probability = poisson.pmf(6, rate)
    print("P(X = 6):", probability)

    x = np.arange(0, 13)
    y = poisson.pmf(x, rate)
    plt.bar(x, y)
    plt.xlabel("Number of Customers")
    plt.ylabel("Probability")
    plt.title("Poisson Distribution")
    plt.show()


if __name__ == '__main__':
    q13_poisson_distribution()
