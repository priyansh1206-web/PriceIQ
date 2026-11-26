
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "cleaned_pricing_data_v2.csv"
MODEL_PATH = ROOT / "models" / "best_demand_model.joblib"


class PricingEngine:

    def __init__(self):
        if not DATA_PATH.exists():
            raise FileNotFoundError("Cleaned dataset not found.")

        if not MODEL_PATH.exists():
            raise FileNotFoundError("Trained demand model not found.")

        self.data = pd.read_csv(DATA_PATH, parse_dates=["date"])
        self.model = joblib.load(MODEL_PATH)

        self.data = self.data.dropna(
            subset=["product_id", "date", "historical_sales_quantity"]
        )

    def get_products(self):
        return sorted(self.data["product_id"].unique().tolist())

    def get_product_details(self, product_id):

        product_data = self.data[
            self.data["product_id"] == product_id
        ].sort_values("date")

        if product_data.empty:
            raise ValueError("Product not found.")

        latest = product_data.iloc[-1].copy()

        return {
            "product_id": product_id,
            "category": latest["product_category"],
            "current_price": float(latest["current_price"]),
            "competitor_price": float(latest["competitor_price"]),
            "discount_percentage": float(latest["discount_percentage"]),
            "product_rating": float(latest["product_rating"]),
            "promotion_flag": int(latest["promotion_flag"]),
            "customer_demand_level": latest["customer_demand_level"],
            "seasonality_indicator": latest["seasonality_indicator"],
            "reference_date": latest["date"],
        }

    def predict_scenarios(self, product_id, prices):

        if not prices:
            raise ValueError("Provide at least one price.")

        if any(not np.isfinite(float(price)) or float(price) <= 0 for price in prices):
            raise ValueError("All prices must be positive finite numbers.")

        details = self.get_product_details(product_id)

        rows = []

        reference_date = pd.Timestamp(details["reference_date"])

        for price in prices:

            row = {
                "current_price": float(price),
                "competitor_price": details["competitor_price"],
                "discount_percentage": details["discount_percentage"],
                "product_rating": details["product_rating"],
                "promotion_flag": details["promotion_flag"],
                "day_of_week": reference_date.dayofweek,
                "month": reference_date.month,
                "day_of_month": reference_date.day,
                "product_id": details["product_id"],
                "product_category": details["category"],
                "customer_demand_level": details["customer_demand_level"],
                "seasonality_indicator": details["seasonality_indicator"],
            }

            rows.append(row)

        input_data = pd.DataFrame(rows)

        predicted_demand = np.maximum(
            self.model.predict(input_data), 0
        )

        results = pd.DataFrame({
            "product_id": product_id,
            "simulated_price": [float(price) for price in prices],
            "predicted_demand": predicted_demand,
        })

        results["estimated_revenue"] = (
            results["simulated_price"] * results["predicted_demand"]
        )

        return results.sort_values(
            "simulated_price"
        ).reset_index(drop=True)
