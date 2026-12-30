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


def q24_temperature_models():
    np.random.seed(4)
    X = np.linspace(0, 24, 80).reshape(-1, 1)
    y = 20 + 5 * np.sin(2 * np.pi * X.ravel() / 24)
    y += np.random.normal(0, 0.8, len(y))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )
    x_plot = np.linspace(0, 24, 300).reshape(-1, 1)

    plt.scatter(X_train, y_train, label="Training data")
    plt.scatter(X_test, y_test, label="Testing data")

    for degree in [1, 3, 12]:
        model = make_pipeline(
            PolynomialFeatures(degree),
            LinearRegression()
        )
        model.fit(X_train, y_train)
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)
        print(f"Degree {degree} Training MSE:",
              mean_squared_error(y_train, train_pred))
        print(f"Degree {degree} Testing MSE:",
              mean_squared_error(y_test, test_pred))
        plt.plot(x_plot, model.predict(x_plot), label=f"Degree {degree}")

    plt.xlabel("Time (Hours)")
    plt.ylabel("Temperature")
    plt.title("Temperature Prediction Model Comparison")
    plt.legend()
    plt.show()


if __name__ == '__main__':
    q24_temperature_models()
