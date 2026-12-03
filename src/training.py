"""Train four hand-written regression algorithms without scikit-learn."""
from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.algorithms.linear_regression import LinearRegression
from src.algorithms.decision_tree import DecisionTreeRegressor
from src.algorithms.random_forest import RandomForestRegressor
from src.algorithms.gradient_boosting import GradientBoostingRegressor
from src.feature_engineering import engineer_dataframe

ROOT = Path(__file__).resolve().parents[1]
CATEGORICAL_COLUMNS = {
    "product_id", "product_name", "category", "customer_id", "customer_gender", "country"
}


class TabularPreprocessor:
    """Impute, standardize numeric columns, and one-hot encode categories."""

    def __init__(self) -> None:
        self.numeric_columns: list[str] = []
        self.categorical_columns: list[str] = []
        self.medians: dict[str, float] = {}
        self.means: dict[str, float] = {}
        self.scales: dict[str, float] = {}
        self.categories: dict[str, list[str]] = {}
        self.feature_names: list[str] = []

    @staticmethod
    def _as_category(values: pd.Series) -> pd.Series:
        return values.astype("string").fillna("__MISSING__").astype(str)

    def fit(self, frame: pd.DataFrame) -> "TabularPreprocessor":
        self.categorical_columns = [
            column for column in frame.columns
            if column in CATEGORICAL_COLUMNS
            or pd.api.types.is_object_dtype(frame[column])
            or pd.api.types.is_string_dtype(frame[column])
            or isinstance(frame[column].dtype, pd.CategoricalDtype)
        ]
        self.numeric_columns = [
            column for column in frame.columns if column not in self.categorical_columns
        ]

        self.medians = {}
        self.means = {}
        self.scales = {}
        for column in self.numeric_columns:
            values = pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
            median = float(values.median()) if values.notna().any() else 0.0
            filled = values.fillna(median).to_numpy(dtype=float)
            mean = float(filled.mean())
            scale = float(filled.std())
            self.medians[column] = median
            self.means[column] = mean
            self.scales[column] = scale if scale > 1e-12 else 1.0

        self.categories = {}
        for column in self.categorical_columns:
            values = self._as_category(frame[column])
            self.categories[column] = sorted(values.unique().tolist())

        self.feature_names = list(self.numeric_columns)
        for column in self.categorical_columns:
            self.feature_names.extend(
                f"{column}={category}" for category in self.categories[column]
            )
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        if not self.feature_names:
            raise RuntimeError("Call fit() before transform().")
        pieces: list[np.ndarray] = []

        for column in self.numeric_columns:
            if column in frame.columns:
                values = pd.to_numeric(frame[column], errors="coerce").replace(
                    [np.inf, -np.inf], np.nan
                )
            else:
                values = pd.Series(np.nan, index=frame.index)
            filled = values.fillna(self.medians[column]).to_numpy(dtype=float)
            standardized = (filled - self.means[column]) / self.scales[column]
            pieces.append(standardized.reshape(-1, 1))

        for column in self.categorical_columns:
            if column in frame.columns:
                values = self._as_category(frame[column]).to_numpy()
            else:
                values = np.full(len(frame), "__MISSING__", dtype=object)
            known_categories = self.categories[column]
            encoded = np.zeros((len(frame), len(known_categories)), dtype=float)
            lookup = {category: index for index, category in enumerate(known_categories)}
            for row_index, value in enumerate(values):
                category_index = lookup.get(value)
                if category_index is not None:
                    encoded[row_index, category_index] = 1.0
            pieces.append(encoded)

        if not pieces:
            return np.zeros((len(frame), 0), dtype=float)
        return np.concatenate(pieces, axis=1)


class TrainedModel:
    """Keep preprocessing and a custom estimator together for later prediction."""

    def __init__(self, preprocessor: TabularPreprocessor, estimator: Any, name: str) -> None:
        self.preprocessor = preprocessor
        self.estimator = estimator
        self.name = name
        self.feature_names = list(preprocessor.feature_names)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        transformed = self.preprocessor.transform(frame)
        predictions = np.asarray(self.estimator.predict(transformed), dtype=float).reshape(-1)
        # Revenue cannot be negative, so apply the same business constraint to
        # validation, test evaluation, and future predictions.
        return np.maximum(predictions, 0.0)

    @property
    def feature_importances_(self) -> np.ndarray:
        if hasattr(self.estimator, "feature_importances_"):
            return np.asarray(self.estimator.feature_importances_, dtype=float)
        if hasattr(self.estimator, "coef_"):
            return np.abs(np.asarray(self.estimator.coef_, dtype=float).reshape(-1))
        return np.zeros(len(self.feature_names), dtype=float)


class MeanBaseline:
    """Simple reference model that always predicts the training-target mean."""

    def __init__(self) -> None:
        self.mean_: float = 0.0

    def fit(self, y: np.ndarray) -> "MeanBaseline":
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.full(len(frame), max(0.0, self.mean_), dtype=float)


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calculate regression metrics with NumPy only."""
    actual = np.asarray(y_true, dtype=float).reshape(-1)
    predicted = np.asarray(y_pred, dtype=float).reshape(-1)
    errors = actual - predicted
    mae = float(np.mean(np.abs(errors)))
    mse = float(np.mean(errors ** 2))
    total_variation = float(np.sum((actual - actual.mean()) ** 2))
    r2 = 1.0 - float(np.sum(errors ** 2)) / total_variation if total_variation > 0 else 0.0
    return {"MAE": mae, "MSE": mse, "RMSE": float(np.sqrt(mse)), "R2": r2}


def _time_series_splits(row_count: int, n_splits: int = 3) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create expanding-window folds while keeping later rows in validation."""
    test_size = row_count // (n_splits + 1)
    first_train_size = row_count - test_size * n_splits
    if test_size < 1 or first_train_size < 2:
        raise ValueError("Not enough rows for the requested time-series cross-validation.")

    folds = []
    for fold_index in range(n_splits):
        train_end = first_train_size + fold_index * test_size
        valid_end = train_end + test_size
        train_indices = np.arange(0, train_end)
        valid_indices = np.arange(train_end, valid_end)
        folds.append((train_indices, valid_indices))
    return folds


def _new_estimator(model_name: str, params: dict[str, Any], seed: int = 42) -> Any:
    if model_name == "LinearRegression":
        return LinearRegression(alpha=params["alpha"])
    if model_name == "DecisionTree":
        return DecisionTreeRegressor(
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            min_samples_leaf=params["min_samples_leaf"],
            random_state=seed,
        )
    if model_name == "RandomForest":
        return RandomForestRegressor(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            max_features=params["max_features"],
            random_state=seed,
        )
    if model_name == "GradientBoosting":
        return GradientBoostingRegressor(
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            random_state=seed,
        )
    raise ValueError(f"Unknown model: {model_name}")


def _parameter_candidates() -> dict[str, list[dict[str, Any]]]:
    """Small, readable grids chosen for this 409-row training dataset."""
    return {
        "LinearRegression": [
            {"alpha": alpha} for alpha in (0.1, 1.0, 10.0)
        ],
        "DecisionTree": [
            {"max_depth": depth, "min_samples_split": 16, "min_samples_leaf": leaf}
            for depth, leaf in itertools.product((2, 3, 4), (8, 14))
        ],
        "RandomForest": [
            {
                "n_estimators": 50,
                "max_depth": depth,
                "min_samples_leaf": 8,
                "max_features": feature_fraction,
            }
            for depth, feature_fraction in itertools.product((3, 5), ("sqrt", 0.7))
        ],
        "GradientBoosting": [
            {
                "n_estimators": rounds,
                "learning_rate": rate,
                "max_depth": depth,
                "min_samples_leaf": 10,
            }
            for rounds, rate, depth in (
                (40, 0.03, 1), (70, 0.03, 1),
                (40, 0.06, 2), (70, 0.06, 2),
            )
        ],
    }


def _make_validation_features(
    train_base: pd.DataFrame,
    y_train: np.ndarray,
    train_indices: np.ndarray,
    valid_indices: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build validation features from the fold's training history only.

    This prevents the validation block's own target values from becoming its
    historical features. It mirrors the final holdout: later rows only see the
    transactions available before the validation period starts.
    """
    fold_history_data = train_base.iloc[train_indices].copy()
    fold_history_data["sales"] = y_train[train_indices]
    _, fold_history = engineer_dataframe(fold_history_data, update_history=True)

    validation_base = train_base.iloc[valid_indices].copy()
    validation_features, _ = engineer_dataframe(
        validation_base, history=fold_history, update_history=False
    )
    return validation_features, fold_history_data


def _cross_validate_candidate(
    model_name: str,
    params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    train_base: pd.DataFrame,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[float, float]:
    fold_mae: list[float] = []
    for fold_number, (train_indices, valid_indices) in enumerate(folds, start=1):
        X_fold_train = X_train.iloc[train_indices]
        y_fold_train = y_train[train_indices]
        X_fold_valid, _ = _make_validation_features(
            train_base, y_train, train_indices, valid_indices
        )

        preprocessor = TabularPreprocessor().fit(X_fold_train)
        transformed_train = preprocessor.transform(X_fold_train)
        transformed_valid = preprocessor.transform(X_fold_valid)
        estimator = _new_estimator(model_name, params, seed=42 + fold_number)
        estimator.fit(transformed_train, y_fold_train)
        prediction = np.maximum(estimator.predict(transformed_valid), 0.0)
        fold_mae.append(float(np.mean(np.abs(y_train[valid_indices] - prediction))))

    return float(np.mean(fold_mae)), float(np.std(fold_mae))


def _metric_row(name: str, y_true: np.ndarray, y_pred: np.ndarray, cv_mae: float) -> dict:
    row = {"model": name, **calculate_metrics(y_true, y_pred)}
    row["CV_MAE"] = float(cv_mae)
    return row


def _plot_model_comparison(metrics: pd.DataFrame, figures_dir: Path) -> None:
    ordered = metrics.sort_values("MAE")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(ordered["model"], ordered["MAE"])
    ax.set_title("Test-set MAE by model (lower is better)")
    ax.set_ylabel("MAE (sales units)")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(figures_dir / "model_comparison_mae.png", dpi=180)
    plt.close(fig)


def _plot_actual_predicted(y_true: np.ndarray, y_pred: np.ndarray, figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, alpha=0.7)
    lower = float(min(np.min(y_true), np.min(y_pred)))
    upper = float(max(np.max(y_true), np.max(y_pred)))
    ax.plot([lower, upper], [lower, upper], linestyle="--")
    ax.set_xlabel("Actual sales")
    ax.set_ylabel("Predicted sales")
    ax.set_title("Actual vs predicted sales (test set)")
    fig.tight_layout()
    fig.savefig(figures_dir / "actual_vs_predicted.png", dpi=180)
    plt.close(fig)


def _save_feature_importance(model: TrainedModel, figures_dir: Path, models_dir: Path) -> None:
    values = model.feature_importances_
    if len(values) != len(model.feature_names) or not np.any(values):
        return
    table = pd.DataFrame({"feature": model.feature_names, "importance": values})
    table = table.sort_values("importance", ascending=False).head(20)
    table.to_csv(models_dir / "feature_importance.csv", index=False)
    plot_data = table.sort_values("importance")
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(plot_data["feature"], plot_data["importance"])
    label = "Absolute coefficient" if hasattr(model.estimator, "coef_") else "Feature importance"
    ax.set_title(f"Top 20 features — {label}")
    ax.set_xlabel(label)
    fig.tight_layout()
    fig.savefig(figures_dir / "feature_importance.png", dpi=180)
    plt.close(fig)


def train_models(data_dir: str = "data/processed", save_model_dir: str = "models") -> dict:
    data_folder = ROOT / data_dir
    models_dir = ROOT / save_model_dir
    figures_dir = ROOT / "figures"
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    X_train = pd.read_csv(data_folder / "X_train_fe.csv")
    X_test = pd.read_csv(data_folder / "X_test_fe.csv")
    train_base = pd.read_csv(data_folder / "train_base.csv")
    y_train = pd.read_csv(data_folder / "y_train.csv")["sales"].to_numpy(dtype=float)
    y_test = pd.read_csv(data_folder / "y_test.csv")["sales"].to_numpy(dtype=float)

    forbidden = {"quantity", "sales", "order_id"}.intersection(X_train.columns)
    if forbidden:
        raise ValueError(f"Target leakage / identifier columns found in X: {sorted(forbidden)}")
    if len(X_train) != len(y_train) or len(X_test) != len(y_test):
        raise ValueError("Feature and target row counts do not match.")
    if len(train_base) != len(X_train):
        raise ValueError("train_base.csv and X_train_fe.csv row counts do not match.")

    folds = _time_series_splits(len(X_train), n_splits=3)
    parameter_grid = _parameter_candidates()
    best_params_by_model: dict[str, dict[str, Any]] = {}
    cv_summary: dict[str, float] = {}
    tuning_rows: list[dict[str, Any]] = []

    print("Training 4 custom regression algorithms (NumPy/Pandas only)...")
    for model_name, candidates in parameter_grid.items():
        best_score = float("inf")
        best_std = float("inf")
        best_params: dict[str, Any] = {}
        print(f"\nTuning {model_name}: {len(candidates)} parameter settings")
        for candidate_number, params in enumerate(candidates, start=1):
            mean_mae, std_mae = _cross_validate_candidate(
                model_name, params, X_train, y_train, train_base, folds
            )
            tuning_rows.append({
                "model": model_name,
                "params": json.dumps(params, sort_keys=True),
                "CV_MAE": mean_mae,
                "CV_MAE_std": std_mae,
            })
            print(f"  [{candidate_number}/{len(candidates)}] CV MAE={mean_mae:.2f} | {params}")
            if mean_mae < best_score:
                best_score = mean_mae
                best_std = std_mae
                best_params = params.copy()

        best_params_by_model[model_name] = best_params
        cv_summary[model_name] = best_score
        print(f"  Best CV MAE={best_score:.2f} (std={best_std:.2f})")

    # Fit each selected configuration once on the complete training partition.
    fitted: dict[str, TrainedModel] = {}
    results: list[dict] = []
    for model_index, model_name in enumerate(parameter_grid, start=1):
        preprocessor = TabularPreprocessor().fit(X_train)
        estimator = _new_estimator(model_name, best_params_by_model[model_name], seed=42)
        estimator.fit(preprocessor.transform(X_train), y_train)
        trained_model = TrainedModel(preprocessor, estimator, model_name)
        prediction = trained_model.predict(X_test)
        fitted[model_name] = trained_model
        results.append(_metric_row(model_name, y_test, prediction, cv_summary[model_name]))
        joblib.dump(trained_model, models_dir / f"{model_name}.joblib")
        print(f"\n[{model_index}/4] {model_name}: test MAE={results[-1]['MAE']:.2f}")

    # Dummy mean is intentionally simple: it gives a reference score to beat.
    dummy = MeanBaseline().fit(y_train)
    dummy_prediction = dummy.predict(X_test)
    dummy_cv_scores = []
    for train_indices, valid_indices in folds:
        fold_mean = float(y_train[train_indices].mean())
        dummy_cv_scores.append(float(np.mean(np.abs(y_train[valid_indices] - fold_mean))))
    dummy_cv_mae = float(np.mean(dummy_cv_scores))
    results.append(_metric_row("DummyMean", y_test, dummy_prediction, dummy_cv_mae))
    joblib.dump(dummy, models_dir / "DummyMean.joblib")

    metrics = pd.DataFrame(results).sort_values("CV_MAE").reset_index(drop=True)
    metrics.to_csv(models_dir / "metrics.csv", index=False)
    pd.DataFrame(tuning_rows).sort_values(["model", "CV_MAE"]).to_csv(
        models_dir / "tuning_results.csv", index=False
    )

    best_name = str(metrics.iloc[0]["model"])
    if best_name == "DummyMean":
        best_model = dummy
        best_prediction = dummy_prediction
        best_model_object = dummy
    else:
        best_model = fitted[best_name]
        best_prediction = best_model.predict(X_test)
        best_model_object = best_model

    history_path = data_folder / "feature_history.joblib"
    history = joblib.load(history_path) if history_path.exists() else {"products": {}, "customers": {}}
    bundle = {
        "model": best_model_object,
        "model_name": best_name,
        "target": "sales",
        "feature_columns": X_train.columns.tolist(),
        "history": history,
        "target_definition": "unit_price * quantity",
        "quantity_is_excluded_from_current_features": True,
        "algorithm_implementations_are_custom": True,
    }
    joblib.dump(bundle, models_dir / "best_sales_model.joblib")

    pd.DataFrame({
        "actual_sales": y_test,
        "predicted_sales": best_prediction,
        "absolute_error": np.abs(y_test - best_prediction),
    }).to_csv(models_dir / "predictions.csv", index=False)

    _plot_model_comparison(pd.DataFrame(results), figures_dir)
    _plot_actual_predicted(y_test, best_prediction, figures_dir)
    if best_name != "DummyMean":
        _save_feature_importance(best_model, figures_dir, models_dir)

    best_metrics = next(row for row in results if row["model"] == best_name)
    model_names = list(parameter_grid)
    summary = {
        "best_model": best_name,
        "selection_basis": "lowest time-series cross-validation MAE",
        "best_parameters": best_params_by_model.get(best_name, {}),
        "best_model_test_metrics": best_metrics,
        "models_compared": model_names + ["DummyMean"],
        "implementation": "custom NumPy/Pandas classes; no scikit-learn estimators or utilities",
        "baseline_improved_on_test_mae": bool(
            best_metrics["MAE"] < next(row["MAE"] for row in results if row["model"] == "DummyMean")
        ),
    }
    (models_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\nTest-set comparison (lower MAE/RMSE is better; higher R2 is better):")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"\nSelected {best_name} using training-only time-series CV MAE.")
    print(f"Improves over Dummy Mean on test MAE: {summary['baseline_improved_on_test_mae']}")
    print(f"Saved custom model bundle: {models_dir / 'best_sales_model.joblib'}")
    return summary


if __name__ == "__main__":
    train_models()
