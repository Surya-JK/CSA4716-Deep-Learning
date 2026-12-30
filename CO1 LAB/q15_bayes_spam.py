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


def q15_bayes_spam():
    prior_spam = 0.30
    prize_given_spam = 0.70
    prize_given_not_spam = 0.10

    prize_probability = (prize_given_spam * prior_spam) + (
        prize_given_not_spam * (1 - prior_spam)
    )
    posterior_spam = (prize_given_spam * prior_spam) / prize_probability

    print("Prior probability of spam:", prior_spam)
    print("Probability email is spam given 'prize':", posterior_spam)

    plt.bar(["Prior Spam", "Posterior Spam"],
            [prior_spam, posterior_spam])
    plt.ylabel("Probability")
    plt.title("Spam Probability Before and After Observing 'prize'")
    plt.ylim(0, 1)
    plt.show()


if __name__ == '__main__':
    q15_bayes_spam()
