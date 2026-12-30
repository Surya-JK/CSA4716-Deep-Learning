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


def q25_learning_curves():
    np.random.seed(5)
    X = np.linspace(-3, 3, 100).reshape(-1, 1)
    y = 2 + X.ravel() - 0.5 * X.ravel() ** 2 + 0.15 * X.ravel() ** 3
    y += np.random.normal(0, 0.5, len(y))

    models = {
        "Linear Regression": LinearRegression(),
        "Polynomial Degree 10": make_pipeline(
            PolynomialFeatures(10),
            LinearRegression()
        )
    }

    for name, model in models.items():
        sizes, train_scores, validation_scores = learning_curve(
            model,
            X,
            y,
            cv=5,
            train_sizes=np.linspace(0.2, 1.0, 5),
            scoring="neg_mean_squared_error"
        )
        train_error = -np.mean(train_scores, axis=1)
        validation_error = -np.mean(validation_scores, axis=1)

        plt.plot(sizes, train_error, marker="o", label="Training error")
        plt.plot(sizes, validation_error, marker="o",
                 label="Validation error")
        plt.xlabel("Number of Training Samples")
        plt.ylabel("Mean Squared Error")
        plt.title(f"Learning Curve - {name}")
        plt.legend()
        plt.grid(True)
        plt.show()


if __name__ == '__main__':
    q25_learning_curves()
