"""Evaluate the custom saved models on the untouched chronological test set."""
from pathlib import Path

import joblib
import pandas as pd

from src.training import calculate_metrics

ROOT = Path(__file__).resolve().parents[1]


def evaluate_models(data_dir: str = "data/processed", model_dir: str = "models") -> pd.DataFrame:
    data_folder = ROOT / data_dir
    models_folder = ROOT / model_dir
    X_test = pd.read_csv(data_folder / "X_test_fe.csv")
    y_test = pd.read_csv(data_folder / "y_test.csv")["sales"].to_numpy(dtype=float)
    rows = []

    for model_file in sorted(models_folder.glob("*.joblib")):
        if model_file.name in {"best_sales_model.joblib", "feature_history.joblib"}:
            continue
        model = joblib.load(model_file)
        prediction = model.predict(X_test)
        rows.append({"model": model_file.stem, **calculate_metrics(y_test, prediction)})

    result = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
    result.to_csv(models_folder / "evaluation_metrics.csv", index=False)
    print(result.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    return result


if __name__ == "__main__":
    evaluate_models()
