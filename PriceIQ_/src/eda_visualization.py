
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "cleaned_pricing_data_v2.csv"
FIG_DIR = ROOT / "reports" / "figures" / "v2"
REPORT_DIR = ROOT / "reports"

sns.set_theme(style="whitegrid", palette="deep")

REQUIRED_COLUMNS = [
    "date",
    "product_id",
    "product_category",
    "current_price",
    "competitor_price",
    "historical_sales_quantity",
    "discount_percentage",
    "inventory_level",
    "product_rating",
    "promotion_flag",
    "revenue",
]


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Cleaned v2 dataset not found. Run preprocessing.py first."
        )

    df = pd.read_csv(DATA_PATH, parse_dates=["date"])

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    return df


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(FIG_DIR / filename, dpi=160, bbox_inches="tight")
    plt.close()


def prepare_data(df):
    data = df.copy()

    numeric = [
        "current_price",
        "competitor_price",
        "historical_sales_quantity",
        "discount_percentage",
        "inventory_level",
        "product_rating",
        "promotion_flag",
        "revenue",
    ]

    for col in numeric:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    return data


# 1. Price vs demand
def plot_price_vs_sales(df):
    data = df.dropna(
        subset=["current_price", "historical_sales_quantity",
                "product_category"]
    )

    data = data[
        (data["current_price"] > 0)
        & (data["historical_sales_quantity"] >= 0)
    ]

    sample = data.sample(min(2000, len(data)), random_state=42)

    plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=sample,
        x="current_price",
        y="historical_sales_quantity",
        hue="product_category",
        alpha=0.65,
        s=35,
    )

    plt.title("Product Price vs Historical Sales")
    plt.xlabel("Current Price")
    plt.ylabel("Historical Units Sold")

    save_plot("01_price_vs_sales.png")


# 2. Daily demand
def plot_daily_demand(df):
    daily = df.groupby("date", as_index=False).agg(
        units_sold=("historical_sales_quantity", "sum")
    )

    plt.figure(figsize=(11, 5))

    sns.lineplot(
        data=daily,
        x="date",
        y="units_sold",
        marker="o",
    )

    plt.title("Daily Sales Demand Trend")
    plt.xlabel("Date")
    plt.ylabel("Units Sold")

    save_plot("02_daily_demand.png")


# 3. Daily revenue
def plot_daily_revenue(df):
    daily = df.groupby("date", as_index=False).agg(
        total_revenue=("revenue", "sum")
    )

    plt.figure(figsize=(11, 5))

    sns.lineplot(
        data=daily,
        x="date",
        y="total_revenue",
    )

    plt.title("Daily Revenue Trend")
    plt.xlabel("Date")
    plt.ylabel("Revenue")

    save_plot("03_daily_revenue.png")


# 4. Own price vs competitor price
def plot_competitor_comparison(df):
    data = df.dropna(
        subset=["product_category", "current_price", "competitor_price"]
    )

    data = data[
        (data["current_price"] > 0)
        & (data["competitor_price"] > 0)
    ]

    summary = data.groupby("product_category").agg(
        own_average_price=("current_price", "mean"),
        competitor_average_price=("competitor_price", "mean"),
    ).reset_index()

    melted = summary.melt(
        id_vars="product_category",
        var_name="price_type",
        value_name="average_price",
    )

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=melted,
        x="product_category",
        y="average_price",
        hue="price_type",
    )

    plt.title("Own Price vs Competitor Price by Category")
    plt.xlabel("Product Category")
    plt.ylabel("Average Price")
    plt.xticks(rotation=20)

    save_plot("04_competitor_comparison.png")


# 5. Price-demand relationship by price bins
# This is NOT a causal elasticity estimate.
def plot_price_demand_bins(df):
    data = df.dropna(
        subset=["current_price", "historical_sales_quantity"]
    ).copy()

    data = data[data["current_price"] > 0]

    data["price_group"] = pd.qcut(
        data["current_price"],
        q=10,
        duplicates="drop",
    )

    summary = data.groupby(
        "price_group",
        observed=True
    ).agg(
        average_price=("current_price", "mean"),
        average_demand=("historical_sales_quantity", "mean"),
        records=("product_id", "size"),
    ).reset_index()

    plt.figure(figsize=(9, 6))

    sns.lineplot(
        data=summary,
        x="average_price",
        y="average_demand",
        marker="o",
    )

    plt.title("Average Demand Across Price Groups (Observational)")
    plt.xlabel("Average Price")
    plt.ylabel("Average Units Sold")

    save_plot("05_price_demand_groups.png")

    return summary


# 6. Category performance
def plot_category_performance(df):
    data = df.dropna(subset=["product_category"])

    summary = data.groupby("product_category").agg(
        total_revenue=("revenue", "sum"),
        total_units=("historical_sales_quantity", "sum"),
        average_price=("current_price", "mean"),
        average_rating=("product_rating", "mean"),
        product_count=("product_id", "nunique"),
    ).reset_index()

    metrics = [
        ("total_revenue", "Total Revenue by Category"),
        ("total_units", "Total Units Sold by Category"),
        ("average_price", "Average Price by Category"),
        ("average_rating", "Average Rating by Category"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    for ax, (column, title) in zip(axes.flatten(), metrics):
        sns.barplot(
            data=summary,
            x="product_category",
            y=column,
            ax=ax,
        )

        ax.set_title(title)
        ax.tick_params(axis="x", rotation=20)

    fig.suptitle("Category Performance Analysis", fontsize=15)
    fig.tight_layout()

    fig.savefig(
        FIG_DIR / "06_category_performance.png",
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)

    return summary


# 7. Discount vs sales
def plot_discount_vs_sales(df):
    data = df.dropna(
        subset=["discount_percentage", "historical_sales_quantity"]
    )

    plt.figure(figsize=(9, 6))

    sns.scatterplot(
        data=data,
        x="discount_percentage",
        y="historical_sales_quantity",
        hue="promotion_flag",
        alpha=0.65,
    )

    plt.title("Discount Percentage vs Historical Sales")
    plt.xlabel("Discount Percentage")
    plt.ylabel("Units Sold")

    save_plot("07_discount_vs_sales.png")


# 8. Inventory vs demand
def plot_inventory_vs_demand(df):
    data = df.dropna(
        subset=["inventory_level", "historical_sales_quantity"]
    )

    plt.figure(figsize=(9, 6))

    sns.scatterplot(
        data=data,
        x="inventory_level",
        y="historical_sales_quantity",
        hue="product_category",
        alpha=0.65,
    )

    plt.title("Inventory Level vs Historical Demand")
    plt.xlabel("Inventory Level")
    plt.ylabel("Units Sold")

    save_plot("08_inventory_vs_demand.png")


# 9. Correlation heatmap
def plot_correlation(df):
    columns = [
        "current_price",
        "competitor_price",
        "historical_sales_quantity",
        "discount_percentage",
        "inventory_level",
        "product_rating",
        "promotion_flag",
        "revenue",
    ]

    corr = df[columns].corr()

    plt.figure(figsize=(10, 7))

    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
    )

    plt.title("Correlation Between Numerical Variables")

    save_plot("09_correlation_heatmap.png")

    return corr


# 10. Top products by revenue
def plot_top_products(df):
    summary = df.groupby("product_id").agg(
        total_revenue=("revenue", "sum"),
        total_units=("historical_sales_quantity", "sum"),
    ).reset_index()

    top = summary.nlargest(10, "total_revenue")

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=top,
        x="total_revenue",
        y="product_id",
    )

    plt.title("Top 10 Products by Total Revenue")
    plt.xlabel("Total Revenue")
    plt.ylabel("Product ID")

    save_plot("10_top_products.png")

    return top


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = prepare_data(load_data())

    print("Generating EDA visualizations...")

    plot_price_vs_sales(df)
    plot_daily_demand(df)
    plot_daily_revenue(df)
    plot_competitor_comparison(df)

    price_bins = plot_price_demand_bins(df)
    category_summary = plot_category_performance(df)

    plot_discount_vs_sales(df)
    plot_inventory_vs_demand(df)

    correlation = plot_correlation(df)
    top_products = plot_top_products(df)

    price_sales_corr = df[
        ["current_price", "historical_sales_quantity"]
    ].corr().iloc[0, 1]

    promo_sales = df.groupby("promotion_flag")[
        "historical_sales_quantity"
    ].mean().to_dict()

    report = {
        "rows_analyzed": int(len(df)),
        "unique_products": int(df["product_id"].nunique()),
        "unique_categories": int(df["product_category"].nunique()),
        "date_start": str(df["date"].min().date()),
        "date_end": str(df["date"].max().date()),
        "price_sales_correlation": (
            float(price_sales_corr)
            if pd.notna(price_sales_corr)
            else None
        ),
        "promotion_group_average_sales": {
            str(k): float(v)
            for k, v in promo_sales.items()
        },
        "category_performance": category_summary.to_dict(
            orient="records"
        ),
        "price_group_analysis": price_bins.drop(
            columns=["price_group"]
        ).to_dict(orient="records"),
        "top_10_products": top_products.to_dict(
            orient="records"
        ),
        "correlation_matrix": correlation.to_dict(),
        "interpretation_limitations": [
            "Correlation does not establish causation.",
            "Price groups show observational demand patterns, not causal elasticity.",
            "Promotion group differences are not adjusted for seasonality or category.",
            "This analysis does not prove that changing price causes demand to change.",
        ],
        "figures_generated": 10,
    }

    report_path = REPORT_DIR / "eda_summary_v2.json"

    report_path.write_text(
        json.dumps(report, indent=4, default=str),
        encoding="utf-8",
    )

    print("\nEDA COMPLETED SUCCESSFULLY")
    print("=" * 45)
    print(f"Rows analyzed: {len(df)}")
    print(f"Products: {df['product_id'].nunique()}")
    print(f"Categories: {df['product_category'].nunique()}")
    print(f"Price-sales correlation: {price_sales_corr:.4f}")
    print(f"Figures generated: 10")
    print(f"Figures saved in: {FIG_DIR}")
    print(f"Report saved in: {report_path}")


if __name__ == "__main__":
    main()
