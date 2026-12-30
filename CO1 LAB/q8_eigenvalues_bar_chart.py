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


def q8_eigenvalues_bar_chart():
    A = np.array([[4, 2],
                  [2, 4]])
    eigenvalues = np.linalg.eigvals(A)
    print("Eigenvalues:", eigenvalues)

    plt.bar(["Eigenvalue 1", "Eigenvalue 2"], eigenvalues)
    plt.ylabel("Value")
    plt.title("Eigenvalues of Matrix A")
    plt.show()


if __name__ == '__main__':
    q8_eigenvalues_bar_chart()
