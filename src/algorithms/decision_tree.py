"""A simple CART-style Decision Tree for regression, implemented with NumPy."""
from dataclasses import dataclass
import numpy as np


@dataclass
class TreeNode:
    value: float
    feature: int | None = None
    threshold: float | None = None
    left: "TreeNode | None" = None
    right: "TreeNode | None" = None


class DecisionTreeRegressor:
    def __init__(self, max_depth=4, min_samples_split=12,
                 min_samples_leaf=6, max_features=None, random_state=42):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.root_ = None
        self.feature_importances_ = None

    def _features_to_try(self, total):
        if self.max_features is None:
            return total
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(total)))
        if isinstance(self.max_features, float):
            return max(1, min(total, int(np.ceil(total * self.max_features))))
        return max(1, min(total, int(self.max_features)))

    def _best_split(self, X, y):
        n, p = X.shape
        count = np.arange(1, n)
        total, total_sq = y.sum(), y @ y
        parent_error = total_sq - total ** 2 / n
        best_gain, best_split = 0.0, None

        feature_count = self._features_to_try(p)
        features = (self.rng.choice(p, feature_count, replace=False)
                    if feature_count < p else np.arange(p))
        for feature in features:
            order = np.argsort(X[:, feature], kind="mergesort")
            values, target = X[order, feature], y[order]
            left_sum = np.cumsum(target)[:-1]
            left_sq = np.cumsum(target ** 2)[:-1]
            right_count = n - count
            right_sum, right_sq = total - left_sum, total_sq - left_sq
            error = (left_sq - left_sum ** 2 / count
                     + right_sq - right_sum ** 2 / right_count)
            valid = ((count >= self.min_samples_leaf)
                     & (right_count >= self.min_samples_leaf)
                     & (values[:-1] < values[1:]))
            error[~valid] = np.inf
            position = int(np.argmin(error))
            gain = parent_error - error[position]
            if gain > best_gain:
                best_gain = gain
                best_split = (feature, (values[position] + values[position + 1]) / 2, gain)
        return best_split

    def _build(self, X, y, depth):
        node = TreeNode(float(y.mean()))
        if (depth >= self.max_depth or len(y) < self.min_samples_split
                or len(y) < 2 * self.min_samples_leaf or np.allclose(y, y[0])):
            return node

        split = self._best_split(X, y)
        if split is None:
            return node
        feature, threshold, gain = split
        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask
        if left_mask.sum() < self.min_samples_leaf or right_mask.sum() < self.min_samples_leaf:
            return node

        node.feature, node.threshold = int(feature), float(threshold)
        self.importance[feature] += gain
        node.left = self._build(X[left_mask], y[left_mask], depth + 1)
        node.right = self._build(X[right_mask], y[right_mask], depth + 1)
        return node

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float).ravel()
        if X.ndim != 2 or len(X) != len(y) or not len(y):
            raise ValueError("X and y must have the same non-zero row count")
        self.rng = np.random.default_rng(self.random_state)
        self.importance = np.zeros(X.shape[1])
        self.root_ = self._build(X, y, 0)
        total = self.importance.sum()
        self.feature_importances_ = self.importance / total if total else self.importance
        return self

    def _predict(self, node, X):
        if node.feature is None:
            return np.full(len(X), node.value)
        left = X[:, node.feature] <= node.threshold
        result = np.empty(len(X))
        if left.any():
            result[left] = self._predict(node.left, X[left])
        if (~left).any():
            result[~left] = self._predict(node.right, X[~left])
        return result

    def predict(self, X):
        if self.root_ is None:
            raise RuntimeError("Call fit() before predict().")
        return self._predict(self.root_, np.asarray(X, float))
