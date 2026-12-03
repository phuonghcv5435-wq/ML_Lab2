"""Gradient Boosting built with shallow custom regression trees."""
import numpy as np
from src.algorithms.decision_tree import DecisionTreeRegressor


class GradientBoostingRegressor:
    def __init__(self, n_estimators=60, learning_rate=0.05, max_depth=2,
                 min_samples_leaf=8, random_state=42):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.initial_prediction_ = 0.0
        self.trees_ = []
        self.feature_importances_ = None

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float).ravel()
        self.initial_prediction_ = float(y.mean())
        prediction = np.full(len(y), self.initial_prediction_)
        self.trees_, importances = [], []

        for i in range(self.n_estimators):
            residual = y - prediction  # Error that the next tree must learn
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                min_samples_split=2 * self.min_samples_leaf,
                random_state=self.random_state + i + 1,
            ).fit(X, residual)
            prediction += self.learning_rate * tree.predict(X)
            self.trees_.append(tree)
            importances.append(tree.feature_importances_)

        self.feature_importances_ = np.mean(importances, axis=0)
        total = self.feature_importances_.sum()
        if total:
            self.feature_importances_ /= total
        return self

    def predict(self, X):
        if not self.trees_:
            raise RuntimeError("Call fit() before predict().")
        prediction = np.full(len(X), self.initial_prediction_)
        for tree in self.trees_:
            prediction += self.learning_rate * tree.predict(X)
        return prediction
