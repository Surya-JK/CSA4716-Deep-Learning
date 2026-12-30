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


def q21_house_price_models():
    np.random.seed(1)
    X = np.linspace(500, 3000, 40).reshape(-1, 1)
    y = 500000 + 150 * X.ravel() + 0.08 * (X.ravel() ** 2)
    y = y + np.random.normal(0, 80000, len(y))

    x_plot = np.linspace(500, 3000, 300).reshape(-1, 1)
    plt.scatter(X, y, label="Actual data")

    for degree in [1, 2, 10]:
        model = make_pipeline(
            PolynomialFeatures(degree),
            LinearRegression()
        )
        model.fit(X, y)
        prediction = model.predict(x_plot)
        plt.plot(x_plot, prediction, label=f"Degree {degree}")

    plt.xlabel("House Area")
    plt.ylabel("House Price")
    plt.title("Polynomial Regression: House Price Prediction")
    plt.legend()
    plt.show()


if __name__ == '__main__':
    q21_house_price_models()
