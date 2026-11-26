
from pathlib import Path
import json

import pandas as pd
import streamlit as st

from src.pricing_engine import PricingEngine

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="PriceIQ | Smart Pricing",
    page_icon="📊",
    layout="wide"
)

# ---------- Styling ----------
st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
.block-container {
    padding-top: 2rem;
}
.metric-card {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_engine():
    return PricingEngine()


@st.cache_data
def load_eda():
    path = ROOT / "reports" / "eda_summary_v2.json"
    if path.exists():
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    return {}


try:
    engine = load_engine()
    eda = load_eda()
except Exception as error:
    st.error(f"Project loading error: {error}")
    st.stop()


# ---------- Sidebar ----------
st.sidebar.title("📊 PriceIQ")
st.sidebar.caption("AI-Powered Demand & Pricing Analytics")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Pricing Simulator", "Business Insights", "Model Performance"]
)

st.sidebar.divider()
st.sidebar.caption("Dataset: 5,400 cleaned records")
st.sidebar.caption("Products: 60")
st.sidebar.caption("Period: Jan–Mar 2025")


# ---------- Dashboard ----------
if page == "Dashboard":
    st.title("PriceIQ Dashboard")
    st.write("Monitor product demand, pricing and revenue insights.")

    data = engine.data.copy()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Products", data["product_id"].nunique())
    col2.metric("Total Records", f"{len(data):,}")
    col3.metric("Categories", data["product_category"].nunique())

    total_revenue = data["revenue"].sum()
    col4.metric("Historical Revenue", f"₹{total_revenue:,.0f}")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Category-wise Sales")
        category_sales = (
            data.groupby("product_category")["historical_sales_quantity"]
            .sum()
            .sort_values(ascending=False)
        )
        st.bar_chart(category_sales)

    with right:
        st.subheader("Daily Demand Trend")
        daily = (
            data.groupby("date")["historical_sales_quantity"]
            .sum()
            .sort_index()
        )
        st.line_chart(daily)

    st.subheader("Recent Product Records")
    st.dataframe(
        data[[
            "date", "product_id", "product_category",
            "current_price", "historical_sales_quantity", "revenue"
        ]].sort_values("date", ascending=False).head(15),
        use_container_width=True
    )


# ---------- Pricing Simulator ----------
elif page == "Pricing Simulator":
    st.title("AI Pricing Simulator")
    st.write(
        "Test different selling prices and compare model-estimated demand "
        "and revenue for a selected product."
    )

    products = engine.get_products()

    selected_product = st.selectbox(
        "Select Product",
        products
    )

    details = engine.get_product_details(selected_product)

    c1, c2, c3 = st.columns(3)
    c1.metric("Category", str(details["category"]))
    c2.metric("Current Price", f"₹{details['current_price']:,.2f}")
    c3.metric("Competitor Price", f"₹{details['competitor_price']:,.2f}")

    st.divider()
    st.subheader("Enter Price Scenarios")

    default_price = max(1.0, details["current_price"])

    col1, col2, col3 = st.columns(3)

    with col1:
        price_low = st.number_input(
            "Low Price (₹)",
            min_value=0.01,
            value=round(default_price * 0.8, 2)
        )

    with col2:
        price_mid = st.number_input(
            "Current / Mid Price (₹)",
            min_value=0.01,
            value=round(default_price, 2)
        )

    with col3:
        price_high = st.number_input(
            "High Price (₹)",
            min_value=0.01,
            value=round(default_price * 1.2, 2)
        )

    if st.button("Run Price Simulation", type="primary"):
        if len({price_low, price_mid, price_high}) != 3:
            st.warning("Enter three different prices.")
        else:
            try:
                results = engine.predict_scenarios(
                    selected_product,
                    [price_low, price_mid, price_high]
                )

                st.subheader("Simulation Results")
                st.dataframe(
                    results.style.format({
                        "simulated_price": "₹{:.2f}",
                        "predicted_demand": "{:.2f}",
                        "estimated_revenue": "₹{:,.2f}"
                    }),
                    use_container_width=True
                )

                best = results.loc[results["estimated_revenue"].idxmax()]

                a, b = st.columns(2)
                a.metric(
                    "Highest Estimated Revenue",
                    f"₹{best['estimated_revenue']:,.2f}"
                )
                b.metric(
                    "Price in This Scenario",
                    f"₹{best['simulated_price']:,.2f}"
                )

                st.subheader("Price vs Predicted Demand")
                st.line_chart(
                    results.set_index("simulated_price")[
                        ["predicted_demand"]
                    ]
                )

                st.subheader("Estimated Revenue Comparison")
                st.bar_chart(
                    results.set_index("simulated_price")[
                        ["estimated_revenue"]
                    ]
                )

                st.info(
                    "These are model-based estimates, not guaranteed outcomes. "
                    "Other product factors are held constant during simulation."
                )

            except Exception as error:
                st.error(f"Simulation failed: {error}")


# ---------- Business Insights ----------
elif page == "Business Insights":
    st.title("Business & Market Insights")

    data = engine.data.copy()

    st.subheader("Category Performance")

    category = (
        data.groupby("product_category")
        .agg(
            Total_Sales=("historical_sales_quantity", "sum"),
            Average_Price=("current_price", "mean"),
            Total_Revenue=("revenue", "sum"),
            Average_Rating=("product_rating", "mean")
        )
        .sort_values("Total_Revenue", ascending=False)
    )

    st.dataframe(
        category.style.format({
            "Average_Price": "₹{:.2f}",
            "Total_Revenue": "₹{:,.2f}",
            "Average_Rating": "{:.2f}"
        }),
        use_container_width=True
    )

    left, right = st.columns(2)

    with left:
        st.subheader("Promotion vs Average Demand")
        promotion = (
            data.groupby("promotion_flag")["historical_sales_quantity"]
            .mean()
        )
        promotion.index = ["No Promotion" if x == 0 else "Promotion"
                           for x in promotion.index]
        st.bar_chart(promotion)

    with right:
        st.subheader("Product Revenue Leaders")
        top_products = (
            data.groupby("product_id")["revenue"]
            .sum()
            .nlargest(10)
        )
        st.bar_chart(top_products)

    st.caption(
        "These are historical associations in the dataset. "
        "They do not establish that promotions caused higher sales."
    )


# ---------- Model Performance ----------
elif page == "Model Performance":
    st.title("Demand Prediction Model Performance")

    report_path = ROOT / "reports" / "model_comparison.json"

    if report_path.exists():
        with open(report_path, "r", encoding="utf-8") as file:
            report = json.load(file)

        st.subheader("Model Evaluation Report")
        st.json(report)

    else:
        st.warning("Model comparison report not found.")

    st.subheader("Actual vs Predicted Demand")

    prediction_path = ROOT / "reports" / "test_predictions.csv"

    if prediction_path.exists():
        predictions = pd.read_csv(prediction_path)
        st.dataframe(predictions.head(30), use_container_width=True)

        st.caption(
            "Predictions are evaluated on a chronological holdout test set."
        )
    else:
        st.warning("Test predictions file not found.")

    st.subheader("EDA Visualizations")

    figure_dir = ROOT / "reports" / "figures" / "v2"

    if figure_dir.exists():
        figures = sorted(figure_dir.glob("*.png"))

        for figure in figures:
            st.image(
                str(figure),
                caption=figure.stem.replace("_", " ").title(),
                use_container_width=True
            )
    else:
        st.warning("EDA figures folder not found.")
