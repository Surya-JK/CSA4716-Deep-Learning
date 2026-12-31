from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)
for degree in [1, 2, 5]:
    model = make_pipeline(
        PolynomialFeatures(degree=degree, include_bias=False),
        StandardScaler(),
        LinearRegression()
    )
    model.fit(X_train, y_train)
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    train_mse = mean_squared_error(y_train, train_pred)
    test_mse = mean_squared_error(y_test, test_pred)
    train_r2 = r2_score(y_train, train_pred)
    test_r2 = r2_score(y_test, test_pred)

    print(f"\nPolynomial degree: {degree}")
    print(f"Training MSE: {train_mse:.2f}, R2: {train_r2:.3f}")
    print(f"Testing MSE : {test_mse:.2f}, R2: {test_r2:.3f}")

    if train_mse > 1.5 * test_mse:
        print("Possible underfitting: training error is relatively high.")
    elif test_mse > 1.5 * train_mse:
        print("Possible overfitting: test error is much higher than train error.")
    else:
        print("Training and testing errors are relatively close.")
