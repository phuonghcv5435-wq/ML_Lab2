import numpy as np

from src.algorithms.linear_regression import LinearRegression
from src.algorithms.decision_tree import DecisionTreeRegressor
from src.algorithms.random_forest import RandomForestRegressor
from src.algorithms.gradient_boosting import GradientBoostingRegressor
from src.training import TabularPreprocessor
import pandas as pd


def synthetic_data():
    rng = np.random.default_rng(7)
    X = rng.uniform(-2.0, 2.0, size=(120, 3))
    y = 5.0 * X[:, 0] - 2.0 * X[:, 1] + 0.5 * X[:, 2] + rng.normal(0, 0.1, len(X))
    return X, y


def test_linear_regression_learns_a_linear_relationship():
    X, y = synthetic_data()
    model = LinearRegression(alpha=0.1).fit(X, y)
    predictions = model.predict(X)
    assert np.mean(np.abs(y - predictions)) < 0.2
    assert len(model.coef_) == X.shape[1]


def test_custom_tree_models_fit_and_predict():
    X, y = synthetic_data()
    models = [
        DecisionTreeRegressor(max_depth=5, min_samples_leaf=3),
        RandomForestRegressor(n_estimators=12, max_depth=5, min_samples_leaf=3),
        GradientBoostingRegressor(n_estimators=20, learning_rate=0.08, max_depth=2, min_samples_leaf=3),
    ]
    for model in models:
        model.fit(X, y)
        predictions = model.predict(X[:10])
        assert predictions.shape == (10,)
        assert np.isfinite(predictions).all()
        assert model.feature_importances_.shape == (X.shape[1],)


def test_custom_preprocessor_handles_unknown_categories():
    training = pd.DataFrame({
        "unit_price": [10.0, 20.0, np.nan],
        "category": ["Books", "Games", "Books"],
        "customer_id": [1, 2, 1],
    })
    incoming = pd.DataFrame({
        "unit_price": [15.0],
        "category": ["Unknown category"],
        "customer_id": [999],
    })
    preprocessor = TabularPreprocessor().fit(training)
    result = preprocessor.transform(incoming)
    assert result.shape == (1, len(preprocessor.feature_names))
    assert np.isfinite(result).all()
