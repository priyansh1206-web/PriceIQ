
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "cleaned_pricing_data_v2.csv"

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures" / "v2"

MODEL_PATH = MODEL_DIR / "best_demand_model.joblib"
METRICS_PATH = REPORT_DIR / "model_comparison.json"
PREDICTIONS_PATH = REPORT_DIR / "test_predictions.csv"

TARGET = "historical_sales_quantity"

NUMERIC_FEATURES = [
    "current_price",
    "competitor_price",
    "discount_percentage",
    "product_rating",
    "promotion_flag",
    "day_of_week",
    "month",
    "day_of_month",
]

CATEGORICAL_FEATURES = [
    "product_id",
    "product_category",
    "customer_demand_level",
    "seasonality_indicator",
]


def load_dataset():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Cleaned v2 data missing. Run preprocessing.py first."
        )

    df = pd.read_csv(DATA_PATH, parse_dates=["date"])

    required = [
        TARGET,
        "date",
        "current_price",
        "competitor_price",
        "discount_percentage",
        "product_rating",
        "promotion_flag",
        *CATEGORICAL_FEATURES,
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    return df


def prepare_dataset(df):
    data = df.copy()
    data = data.dropna(subset=["date", TARGET])
    data = data[data[TARGET] >= 0].copy()

    data["day_of_week"] = data["date"].dt.dayofweek
    data["month"] = data["date"].dt.month
    data["day_of_month"] = data["date"].dt.day

    features = data[
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    ].copy()

    target = data[TARGET].copy()

    return features, target, data


def chronological_split(features, target, data):
    unique_dates = np.sort(data["date"].unique())

    if len(unique_dates) < 10:
        raise ValueError("Not enough unique dates for 60/20/20 splitting.")

    train_end = int(len(unique_dates) * 0.60)
    validation_end = int(len(unique_dates) * 0.80)

    train_dates = unique_dates[:train_end]
    validation_dates = unique_dates[train_end:validation_end]
    test_dates = unique_dates[validation_end:]

    train_mask = data["date"].isin(train_dates)
    validation_mask = data["date"].isin(validation_dates)
    test_mask = data["date"].isin(test_dates)

    X_train = features.loc[train_mask]
    X_validation = features.loc[validation_mask]
    X_test = features.loc[test_mask]

    y_train = target.loc[train_mask]
    y_validation = target.loc[validation_mask]
    y_test = target.loc[test_mask]

    print("\nCHRONOLOGICAL DATA SPLIT")
    print("-" * 40)

    for name, mask in [
        ("Training", train_mask),
        ("Validation", validation_mask),
        ("Testing", test_mask),
    ]:
        dates = data.loc[mask, "date"]
        print(
            f"{name}: {mask.sum()} records | "
            f"{dates.min().date()} to {dates.max().date()}"
        )

    return (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test,
        train_mask,
        validation_mask,
        test_mask,
    )


def build_preprocessor():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])


def build_model(estimator):
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", estimator),
    ])


def calculate_metrics(actual, predicted):
    predicted = np.maximum(predicted, 0)

    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
    }


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset()
    features, target, data = prepare_dataset(df)

    (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test,
        train_mask,
        validation_mask,
        test_mask,
    ) = chronological_split(features, target, data)

    estimators = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
    }

    validation_results = []

    print("\nVALIDATION RESULTS")
    print("=" * 45)

    for name, estimator in estimators.items():
        model = build_model(estimator)

        model.fit(X_train, y_train)

        predictions = np.maximum(model.predict(X_validation), 0)

        metrics = calculate_metrics(y_validation, predictions)

        validation_results.append({
            "name": name,
            "model": model,
            "MAE": metrics["MAE"],
            "RMSE": metrics["RMSE"],
            "R2": metrics["R2"],
        })

        print(f"\n{name}")
        print(f"MAE:  {metrics['MAE']:.4f}")
        print(f"RMSE: {metrics['RMSE']:.4f}")
        print(f"R2:   {metrics['R2']:.4f}")

    # Select the model using validation MAE only.
    best_validation = min(
        validation_results,
        key=lambda item: item["MAE"]
    )

    best_name = best_validation["name"]

    print(f"\nSelected using validation MAE: {best_name}")

    # Refit selected model on training + validation data.
    X_train_validation = pd.concat([X_train, X_validation])
    y_train_validation = pd.concat([y_train, y_validation])

    selected_estimator = estimators[best_name]

    final_model = build_model(selected_estimator)

    final_model.fit(X_train_validation, y_train_validation)

    # Evaluate once on untouched final test data.
    test_predictions = np.maximum(
        final_model.predict(X_test), 0
    )

    final_metrics = calculate_metrics(
        y_test,
        test_predictions
    )

    # Baseline uses training + validation mean.
    baseline_predictions = np.full(
        len(y_test),
        y_train_validation.mean()
    )

    baseline_metrics = calculate_metrics(
        y_test,
        baseline_predictions
    )

    print("\nFINAL TEST RESULTS")
    print("=" * 45)

    print("\nBaseline")
    print(f"MAE:  {baseline_metrics['MAE']:.4f}")
    print(f"RMSE: {baseline_metrics['RMSE']:.4f}")
    print(f"R2:   {baseline_metrics['R2']:.4f}")

    print(f"\n{best_name}")
    print(f"MAE:  {final_metrics['MAE']:.4f}")
    print(f"RMSE: {final_metrics['RMSE']:.4f}")
    print(f"R2:   {final_metrics['R2']:.4f}")

    joblib.dump(final_model, MODEL_PATH)

    test_data = data.loc[test_mask]

    predictions_df = pd.DataFrame({
        "date": test_data["date"].values,
        "product_id": test_data["product_id"].values,
        "actual_sales": y_test.values,
        "predicted_sales": test_predictions,
    })

    predictions_df["prediction_error"] = (
        predictions_df["actual_sales"]
        - predictions_df["predicted_sales"]
    )

    predictions_df.to_csv(PREDICTIONS_PATH, index=False)

    # Actual vs predicted graph.
    plt.figure(figsize=(8, 6))

    plt.scatter(
        predictions_df["actual_sales"],
        predictions_df["predicted_sales"],
        alpha=0.65,
    )

    max_value = max(
        predictions_df["actual_sales"].max(),
        predictions_df["predicted_sales"].max(),
    )

    plt.plot([0, max_value], [0, max_value], "r--")

    plt.title(f"Final Test: Actual vs Predicted — {best_name}")
    plt.xlabel("Actual Units Sold")
    plt.ylabel("Predicted Units Sold")

    plt.tight_layout()

    plt.savefig(
        FIG_DIR / "13_final_test_predictions.png",
        dpi=160,
    )

    plt.close()

    report = {
        "target": TARGET,
        "split_method": "Chronological 60/20/20 date-based split",
        "training_rows": int(len(X_train)),
        "validation_rows": int(len(X_validation)),
        "final_training_rows": int(len(X_train_validation)),
        "testing_rows": int(len(X_test)),
        "training_start": str(data.loc[train_mask, "date"].min().date()),
        "training_end": str(data.loc[train_mask, "date"].max().date()),
        "validation_start": str(data.loc[validation_mask, "date"].min().date()),
        "validation_end": str(data.loc[validation_mask, "date"].max().date()),
        "testing_start": str(data.loc[test_mask, "date"].min().date()),
        "testing_end": str(data.loc[test_mask, "date"].max().date()),
        "validation_model_comparison": [
            {
                "model": item["name"],
                "MAE": item["MAE"],
                "RMSE": item["RMSE"],
                "R2": item["R2"],
            }
            for item in validation_results
        ],
        "selected_model": best_name,
        "final_test_comparison": [
            {
                "model": "Baseline",
                **baseline_metrics,
            },
            {
                "model": best_name,
                **final_metrics,
            },
        ],
        "final_test_metrics": final_metrics,
        "limitations": [
            "The dataset source is not independently verified.",
            "Predictive performance does not establish causal price elasticity.",
            "Only one final chronological test period is used.",
            "Inventory was excluded because its measurement timing is undocumented.",
            "Model selection uses validation data; final test data is not used for model selection.",
        ],
    }

    METRICS_PATH.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\n" + "=" * 50)
    print("DEMAND MODEL VALIDATION COMPLETED")
    print("=" * 50)
    print(f"Selected model: {best_name}")
    print(f"Final test MAE: {final_metrics['MAE']:.4f}")
    print(f"Final test RMSE: {final_metrics['RMSE']:.4f}")
    print(f"Final test R2: {final_metrics['R2']:.4f}")

    print("\nSaved files:")
    print(MODEL_PATH)
    print(METRICS_PATH)
    print(PREDICTIONS_PATH)
    print(FIG_DIR / "13_final_test_predictions.png")


if __name__ == "__main__":
    main()
