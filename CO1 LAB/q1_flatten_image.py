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


def q1_flatten_image():
    A = np.array([[10, 20, 30],
                  [40, 50, 60],
                  [70, 80, 90]])
    vector = A.flatten()
    print("Flattened vector:", vector)
    print("Total pixel intensity:", np.sum(A))


if __name__ == '__main__':
    q1_flatten_image()
