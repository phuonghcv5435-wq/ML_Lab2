"""Linear Regression built with NumPy."""
import numpy as np


class LinearRegression:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.coef_ = None
        self.intercept_ = 0.0

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float).ravel()
        x_mean, y_mean = X.mean(axis=0), y.mean()
        X_centered, y_centered = X - x_mean, y - y_mean
        identity = np.eye(X.shape[1])
        try:
            self.coef_ = np.linalg.solve(
                X_centered.T @ X_centered + self.alpha * identity,
                X_centered.T @ y_centered,
            )
        except np.linalg.LinAlgError:
            self.coef_ = np.linalg.lstsq(X_centered, y_centered, rcond=None)[0]
        self.intercept_ = y_mean - x_mean @ self.coef_
        return self

    def predict(self, X):
        if self.coef_ is None:
            raise RuntimeError("Call fit() before predict().")
        return np.asarray(X, float) @ self.coef_ + self.intercept_
