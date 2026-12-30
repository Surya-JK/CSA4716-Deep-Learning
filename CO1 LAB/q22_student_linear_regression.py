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


def q22_student_linear_regression():
    np.random.seed(2)
    X = np.linspace(1, 10, 50).reshape(-1, 1)
    y = 35 + 4 * X.ravel() + 1.2 * (X.ravel() ** 2)
    y += np.random.normal(0, 5, len(y))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LinearRegression()
    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    print("Training MSE:", mean_squared_error(y_train, train_pred))
    print("Testing MSE:", mean_squared_error(y_test, test_pred))

    order = np.argsort(X_test[:, 0])
    plt.scatter(X, y, label="Actual marks")
    plt.scatter(X_test[order], test_pred[order], label="Predicted marks")
    plt.xlabel("Study Hours")
    plt.ylabel("Marks")
    plt.title("Linear Regression on Nonlinear Student Data")
    plt.legend()
    plt.show()


if __name__ == '__main__':
    q22_student_linear_regression()
