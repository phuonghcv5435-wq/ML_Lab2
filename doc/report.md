# Product Sales Prediction — Results Report

## 1. Objective
Predict transaction sales revenue (`sales`) using product, customer, price, historical, and calendar features.

## 2. Dataset and target
- Clean records: 500 (from 500 source rows).
- Chronological split: 409 train / 91 test records.
- Training dates end: 2022-10-12; test dates begin: 2022-10-13.
- Target definition: `sales = unit_price * quantity`.
- `quantity` is excluded from model features to prevent direct target leakage.

## 3. Method
Preprocessing is implemented in the project's own TabularPreprocessor: numeric missing values use training medians, numeric values are standardized, and categorical values (including product/customer IDs) are one-hot encoded. The four regression algorithms are custom NumPy classes; no scikit-learn estimators or training utilities are used. Duplicate rows and invalid price/quantity/date rows are removed. The test set contains later dates than the training set. Historical popularity, purchase frequency, lifetime value, average sales, and average quantity use only transactions before the row being predicted. Current transaction quantity is excluded from X.

## 4. Model comparison
| Model | MAE | MSE | RMSE | R² | CV MAE |
|---|---:|---:|---:|---:|---:|
| RandomForest | 648.931 | 632551.301 | 795.331 | 0.304 | 603.766 |
| GradientBoosting | 646.385 | 597726.029 | 773.127 | 0.343 | 608.733 |
| DecisionTree | 686.024 | 668043.873 | 817.340 | 0.265 | 613.688 |
| LinearRegression | 657.563 | 665179.213 | 815.585 | 0.269 | 656.750 |
| DummyMean | 811.340 | 945125.931 | 972.176 | -0.039 | 854.401 |

## 5. Selected model
Selected **RandomForest** based on the lowest time-series cross-validation MAE. On the untouched chronological test set: MAE = 648.931, MSE = 632551.301, RMSE = 795.331, and R² = 0.304.

## 6. Local prediction
The selected custom preprocessor, model class, feature columns, and training history are saved in `models/best_sales_model.joblib`. Run `python demo.py` from the project root to load the saved model and predict revenue for the sample transaction.

## 7. Limitations and next steps
The available dataset contains transaction prices, quantities, product/customer identifiers, demographics, country, and dates from 2022-01-01 through 2022-12-31. It does not include reviews, ratings, advertising spend, campaign records, or explicit holiday indicators. Product popularity is therefore approximated by prior transaction count; customer lifetime value is approximated by prior cumulative transaction revenue. EDA examines twelve monthly aggregates, but only one annual cycle is available, so a recurring yearly seasonal pattern cannot be validated reliably. ARIMA/Prophet-style forecasting is therefore not trained on this small one-cycle series. Recommendation systems are also not in scope because the dataset does not include rating/preference feedback.

## 8. Reproducibility
Run `python run_pipeline.py` from the project root. The code uses a chronological holdout and a hand-written expanding-window time-series cross-validation loop for hyperparameter selection; the test set is reserved for final comparison.
