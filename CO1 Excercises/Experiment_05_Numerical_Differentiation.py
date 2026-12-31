import numpy as np

def numerical_derivative(function, x, h=1e-5):
    return (function(x + h) - function(x - h)) / (2 * h)

functions = [
    ("x^2", lambda x: x**2, lambda x: 2*x),
    ("sin(x)", np.sin, np.cos),
    ("e^x", np.exp, np.exp)
]

x = 2.0
for name, function, derivative in functions:
    numerical = numerical_derivative(function, x)
    analytical = derivative(x)
    print(f"\nFunction: {name}, x = {x}")
    print("Numerical derivative :", numerical)
    print("Analytical derivative:", analytical)
    print("Absolute error       :", abs(numerical - analytical))
