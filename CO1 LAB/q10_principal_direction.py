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


def q10_principal_direction():
    C = np.array([[5, 2],
                  [2, 2]])
    eigenvalues, eigenvectors = np.linalg.eig(C)
    index = np.argmax(eigenvalues)
    principal_vector = eigenvectors[:, index]

    print("Eigenvalues:\n", eigenvalues)
    print("Eigenvectors:\n", eigenvectors)
    print("Largest eigenvalue:", eigenvalues[index])
    print("Principal eigenvector:", principal_vector)

    for i in range(2):
        v = eigenvectors[:, i]
        plt.quiver(0, 0, v[0], v[1], angles="xy",
                   scale_units="xy", scale=1, label=f"Eigenvector {i + 1}")
    plt.xlim(-1.2, 1.2)
    plt.ylim(-1.2, 1.2)
    plt.axhline(0, color="black", linewidth=0.7)
    plt.axvline(0, color="black", linewidth=0.7)
    plt.grid(True)
    plt.legend()
    plt.title("Principal Direction and Eigenvectors")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.show()


if __name__ == '__main__':
    q10_principal_direction()
