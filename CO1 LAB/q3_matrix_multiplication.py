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


def q3_matrix_multiplication():
    X = np.array([[30, 60],
                  [35, 70]])
    W = np.array([[0.2, 0.5],
                  [0.4, 0.3]])
    output = np.dot(X, W)
    print("Predicted output matrix:\n", output)


if __name__ == '__main__':
    q3_matrix_multiplication()
