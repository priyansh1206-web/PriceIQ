
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

RAW_PATH = ROOT / "data" / "raw" / "ecommerce_pricing_data.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

# New filenames: old processed files remain untouched.
CLEAN_PATH = PROCESSED_DIR / "cleaned_pricing_data_v2.csv"
FEATURE_PATH = PROCESSED_DIR / "model_features_v2.csv"
TARGET_PATH = PROCESSED_DIR / "model_target_v2.csv"
REPORT_PATH = REPORT_DIR / "preprocessing_report_v2.json"


def detect_outliers(df, columns):
    """Flag IQR outliers without deleting records."""
    flags = pd.Series(False, index=df.index)
    counts = {}

    for col in columns:
        values = pd.to_numeric(df[col], errors="coerce")

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        if pd.isna(iqr) or iqr == 0:
            counts[col] = 0
            continue

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        mask = (values < lower) | (values > upper)
        counts[col] = int(mask.sum())
        flags |= mask.fillna(False)

    return flags, counts


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found: {RAW_PATH}")

    # 1. Load original dataset.
    df = pd.read_csv(RAW_PATH)
    original_rows = len(df)
    original_columns = len(df.columns)

    required_columns = [
        "date",
        "product_id",
        "product_category",
        "current_price",
        "competitor_price",
        "historical_sales_quantity",
        "discount_percentage",
        "inventory_level",
        "product_rating",
        "customer_demand_level",
        "seasonality_indicator",
        "promotion_flag",
        "revenue",
    ]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    # 2. Remove exact duplicate rows only.
    exact_duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()

    # 3. Convert data types.
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    numeric_columns = [
        "current_price",
        "competitor_price",
        "historical_sales_quantity",
        "discount_percentage",
        "inventory_level",
        "product_rating",
        "promotion_flag",
        "revenue",
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 4. Detect invalid values.
    invalid_counts = {}

    for col in ["current_price", "competitor_price"]:
        invalid = df[col] <= 0
        invalid_counts[col] = int(invalid.sum())

        # Never convert negative prices into positive prices.
        df.loc[invalid, col] = np.nan

    invalid_rating = ~df["product_rating"].between(1, 5)
    invalid_counts["product_rating"] = int(invalid_rating.sum())
    df.loc[invalid_rating, "product_rating"] = np.nan

    invalid_discount = ~df["discount_percentage"].between(0, 100)
    invalid_counts["discount_percentage"] = int(invalid_discount.sum())
    df.loc[invalid_discount, "discount_percentage"] = np.nan

    invalid_sales = df["historical_sales_quantity"] < 0
    invalid_counts["historical_sales_quantity"] = int(invalid_sales.sum())
    df.loc[invalid_sales, "historical_sales_quantity"] = np.nan

    invalid_inventory = df["inventory_level"] < 0
    invalid_counts["inventory_level"] = int(invalid_inventory.sum())
    df.loc[invalid_inventory, "inventory_level"] = np.nan

    invalid_dates = int(df["date"].isna().sum())

    # 5. Check duplicate product-date combinations.
    duplicate_product_dates = 0

    if {"product_id", "date"}.issubset(df.columns):
        duplicate_product_dates = int(
            df.duplicated(["product_id", "date"]).sum()
        )

    # 6. Check revenue consistency without overwriting original revenue.
    expected_revenue = (
        df["current_price"] * df["historical_sales_quantity"]
    )

    revenue_mismatch = (
        df["revenue"].notna()
        & expected_revenue.notna()
        & ((df["revenue"] - expected_revenue).abs() > 0.01)
    )

    revenue_mismatches = int(revenue_mismatch.sum())

    # 7. Detect outliers. Do not delete them.
    outlier_columns = [
        "current_price",
        "competitor_price",
        "historical_sales_quantity",
        "discount_percentage",
        "inventory_level",
    ]

    outlier_flags, outlier_counts = detect_outliers(
        df, outlier_columns
    )

    df["outlier_flag"] = outlier_flags.astype(int)

    # 8. Save cleaned dataset with missing values preserved.
    df.to_csv(CLEAN_PATH, index=False)

    # 9. Create separate model features and target.
    # Target: historical sales quantity.
    # Exclude IDs, dates, revenue and target to avoid leakage.
    excluded_columns = [
        "product_id",
        "date",
        "revenue",
        "historical_sales_quantity",
        "outlier_flag",
    ]

    features = df.drop(
        columns=excluded_columns,
        errors="ignore"
    ).copy()

    target = df[["historical_sales_quantity"]].copy()

    # Do not train on rows where the target is unknown.
    valid_target = target["historical_sales_quantity"].notna()

    features = features.loc[valid_target].copy()
    target = target.loc[valid_target].copy()

    # Separate numeric and categorical feature columns.
    feature_numeric = features.select_dtypes(
        include=["number"]
    ).columns.tolist()

    feature_categorical = features.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    # Impute feature values only.
    for col in feature_numeric:
        median_value = features[col].median()

        if pd.notna(median_value):
            features[col] = features[col].fillna(median_value)

    for col in feature_categorical:
        features[col] = features[col].fillna("Unknown")

    # One-hot encode categorical columns.
    features = pd.get_dummies(
        features,
        columns=feature_categorical,
        drop_first=False,
        dtype=int,
    )

    # Do not scale here.
    # Scaling will be fitted on training data inside the ML pipeline.
    features.to_csv(FEATURE_PATH, index=False)
    target.to_csv(TARGET_PATH, index=False)

    # 10. Generate detailed report.
    report = {
        "input_rows": original_rows,
        "input_columns": original_columns,
        "exact_duplicates_removed": exact_duplicates,
        "rows_after_exact_deduplication": len(df),
        "invalid_values_marked_missing": invalid_counts,
        "invalid_dates": invalid_dates,
        "duplicate_product_date_pairs": duplicate_product_dates,
        "revenue_formula_mismatches": revenue_mismatches,
        "outlier_counts_by_column": outlier_counts,
        "rows_flagged_as_outliers": int(df["outlier_flag"].sum()),
        "outliers_deleted": 0,
        "cleaned_dataset_rows": len(df),
        "cleaned_dataset_columns": len(df.columns),
        "model_feature_rows": len(features),
        "model_feature_columns": len(features.columns),
        "model_target_rows": len(target),
        "missing_values_in_cleaned_data": {
            col: int(count)
            for col, count in df.isna().sum().items()
            if count > 0
        },
        "model_target": "historical_sales_quantity",
        "scaling": (
            "Not performed here. Scaling must be fitted only on "
            "training data inside the model pipeline."
        ),
        "data_source_note": (
            "This report checks data quality and internal consistency. "
            "It does not independently verify dataset provenance."
        ),
    }

    REPORT_PATH.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nPREPROCESSING COMPLETED")
    print("=" * 45)
    print(json.dumps(report, indent=4))

    print("\nGenerated files:")
    print(CLEAN_PATH)
    print(FEATURE_PATH)
    print(TARGET_PATH)
    print(REPORT_PATH)


if __name__ == "__main__":
    main()
