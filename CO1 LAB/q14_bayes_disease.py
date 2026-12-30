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


def q14_bayes_disease():
    prior = 0.02
    sensitivity = 0.95
    false_positive = 0.05

    positive_probability = (sensitivity * prior) + (false_positive * (1 - prior))
    posterior = (sensitivity * prior) / positive_probability

    print("Prior probability:", prior)
    print("Posterior probability after positive test:", posterior)

    plt.bar(["Prior", "Posterior"], [prior, posterior])
    plt.ylabel("Probability")
    plt.title("Disease Probability Before and After Positive Test")
    plt.ylim(0, 1)
    plt.show()


if __name__ == '__main__':
    q14_bayes_disease()
