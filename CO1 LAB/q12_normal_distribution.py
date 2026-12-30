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


def q12_normal_distribution():
    mean = 70
    std = 10
    probability = norm.cdf(80, mean, std) - norm.cdf(60, mean, std)
    print("P(60 <= X <= 80):", probability)

    x = np.linspace(40, 100, 500)
    y = norm.pdf(x, mean, std)
    plt.plot(x, y, label="Normal distribution")
    mask = (x >= 60) & (x <= 80)
    plt.fill_between(x[mask], y[mask], alpha=0.4, label="60 to 80")
    plt.xlabel("Examination Marks")
    plt.ylabel("Probability Density")
    plt.title("Normal Distribution")
    plt.legend()
    plt.grid(True)
    plt.show()


if __name__ == '__main__':
    q12_normal_distribution()
