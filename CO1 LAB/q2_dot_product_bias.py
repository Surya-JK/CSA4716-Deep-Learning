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


def q2_dot_product_bias():
    X = np.array([4, 6, 8])
    W = np.array([0.5, 0.3, 0.2])
    b = 2
    output = np.dot(X, W) + b
    print("Predicted output:", output)


if __name__ == '__main__':
    q2_dot_product_bias()
