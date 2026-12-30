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


def q4_gradient_descent():
    W = np.array([0.7, 0.5, 0.9])
    G = np.array([0.2, 0.1, 0.3])
    learning_rate = 0.1
    updated_W = W - learning_rate * G
    print("Updated weight vector:", updated_W)


if __name__ == '__main__':
    q4_gradient_descent()
