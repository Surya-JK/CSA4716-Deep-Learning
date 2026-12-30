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


def q7_covariance_matrix_weather():
    temperature = np.array([22, 25, 28, 30, 32])
    humidity = np.array([80, 75, 68, 60, 55])
    data = np.column_stack((temperature, humidity))
    covariance_matrix = np.cov(data, rowvar=False, ddof=1)
    print("Covariance matrix:\n", covariance_matrix)

    plt.scatter(temperature, humidity)
    plt.xlabel("Temperature")
    plt.ylabel("Humidity")
    plt.title("Temperature vs Humidity")
    plt.grid(True)
    plt.show()


if __name__ == '__main__':
    q7_covariance_matrix_weather()
