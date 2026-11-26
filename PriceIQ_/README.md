# PriceIQ – AI-Powered E-Commerce Demand Prediction & Pricing Analytics

## Project Overview

PriceIQ is a machine learning-based e-commerce analytics application designed to analyze historical product data, predict product demand, and simulate different pricing scenarios.

The project combines data preprocessing, exploratory data analysis, machine learning, and an interactive Streamlit dashboard to help understand the relationship between product pricing, demand, promotions, and estimated revenue.

## Key Features

- **Data Preprocessing:** Handles duplicate records, missing values, invalid values, and outlier identification.
- **Exploratory Data Analysis:** Generates visual insights into product demand, pricing, revenue, discounts, and category performance.
- **Demand Prediction:** Uses machine learning regression models to estimate product demand.
- **Model Comparison:** Evaluates Linear Regression and Random Forest Regression.
- **Pricing Simulator:** Compares predicted demand and estimated revenue across different selling prices.
- **Business Insights:** Displays category performance, promotion-related demand patterns, and top revenue-generating products.
- **Interactive Dashboard:** Provides a Streamlit interface for exploring analytics and model results.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Model Storage | Joblib |
| Dashboard | Streamlit |
| Development Environment | VS Code |

## Dataset Information

The project dataset contains:

- 5,415 original records
- 60 unique products
- 6 product categories
- 90 days of historical data
- Date range: January 1, 2025 – March 31, 2025

After exact duplicate removal, the cleaned dataset contains 5,400 records.

Dataset provenance and collection methodology have not been independently verified.
The dataset is a custom-generated synthetic e-commerce pricing dataset created for this project. It is intended for educational and analytical purposes and does not represent verified real-world transactions.

## Machine Learning Workflow

1. Load and inspect the raw dataset.
2. Identify duplicates, missing values, and invalid values.
3. Prepare cleaned data and model features.
4. Perform exploratory data analysis.
5. Encode categorical variables and scale numerical features.
6. Split the data chronologically into training, validation, and testing sets.
7. Train Linear Regression and Random Forest Regression models.
8. Select the model using validation MAE.
9. Evaluate the selected model on the final test dataset.
10. Save the trained model for use in the pricing engine.

## Model Performance

**Selected Model: Linear Regression**

The model was selected using validation MAE and evaluated on a separate chronological test set.

| Evaluation Metric | Test Result |
|---|---:|
| MAE | 31.8361 |
| RMSE | 49.7972 |
| R² Score | 0.5939 |

The baseline model achieved a test MAE of 64.3863. Linear Regression reduced test MAE by approximately 50.6% compared with this baseline.

These results describe performance on this dataset's holdout period and do not guarantee performance on future or external data.

## Pricing Simulation

The pricing engine allows users to:

1. Select a product.
2. Enter different hypothetical selling prices.
3. Predict demand for each price scenario.
4. Calculate estimated revenue.
5. Compare results through tables and charts.

**Estimated Revenue = Simulated Selling Price × Predicted Demand**

The simulation holds other product characteristics constant. Its outputs are estimates, not guaranteed business outcomes or proof of an optimal market price.

## Dashboard Modules

### 1. Dashboard
Displays product count, historical records, categories, historical revenue, category-wise sales, and daily demand trends.

### 2. Pricing Simulator
Allows users to compare different price scenarios and their predicted demand and estimated revenue.

### 3. Business Insights
Shows category performance, promotion-related demand patterns, and top revenue-generating products.

### 4. Model Performance
Displays model evaluation results, test predictions, and exploratory data analysis visualizations.

## Project Structure

```text
PriceIQ_/
│
├── app.py
├── README.md
├── requirements.txt
├── requirements-lock.txt
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── preprocessing.py
│   ├── eda_visualization.py
│   ├── train_demand_model.py
│   └── pricing_engine.py
│
├── models/
│   └── best_demand_model.joblib
│
└── reports/
    ├── eda_summary_v2.json
    ├── preprocessing_report_v2.json
    ├── model_comparison.json
    ├── test_predictions.csv
    └── figures/
        └── v2/
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd PriceIQ_
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows CMD:

```cmd
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

The dashboard will open in your browser.

## Limitations

- Dataset provenance has not been independently verified.
- The available dataset covers only 90 days.
- Model performance may change on new or external datasets.
- Pricing