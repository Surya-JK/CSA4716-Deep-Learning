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


def q6_sample_covariance_scatter():
    study_hours = np.array([2, 4, 6, 8, 10])
    marks = np.array([35, 45, 60, 75, 85])
    covariance = np.cov(study_hours, marks, ddof=1)[0, 1]
    print("Sample covariance:", covariance)

    plt.scatter(study_hours, marks)
    plt.xlabel("Study Hours")
    plt.ylabel("Examination Marks")
    plt.title("Study Hours vs Examination Marks")
    plt.grid(True)
    plt.show()


if __name__ == '__main__':
    q6_sample_covariance_scatter()
