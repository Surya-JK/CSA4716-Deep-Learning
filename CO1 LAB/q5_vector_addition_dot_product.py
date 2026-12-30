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


def q5_vector_addition_dot_product():
    A = np.array([2, 4, 6])
    B = np.array([1, 3, 5])
    print("Vector addition:", A + B)
    print("Dot product:", np.dot(A, B))


if __name__ == '__main__':
    q5_vector_addition_dot_product()
