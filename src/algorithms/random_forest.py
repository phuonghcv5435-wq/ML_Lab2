"""Random Forest built by combining custom Decision Trees."""
import numpy as np
from src.algorithms.decision_tree import DecisionTreeRegressor


class RandomForestRegressor:
    def __init__(self, n_estimators=60, max_depth=5, min_samples_leaf=8,
                 max_features="sqrt", random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.trees_ = []
        self.feature_importances_ = None

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float).ravel()
        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        importances = []

        for i in range(self.n_estimators):
            rows = rng.integers(0, len(y), len(y))  # Bootstrap sampling
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                min_samples_split=2 * self.min_samples_leaf,
                max_features=self.max_features,
                random_state=self.random_state + i + 1,
            ).fit(X[rows], y[rows])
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
        predictions = [tree.predict(X) for tree in self.trees_]
        return np.mean(predictions, axis=0)
