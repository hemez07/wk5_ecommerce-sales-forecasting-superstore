📈 E-Commerce Sales Forecasting — Neural Network Project
📂 Project Overview

This project implements a full pipeline to forecast daily sales for an e-commerce / retail store using a neural network (MLP), with baseline comparisons and proper evaluation. The dataset consists of order-level sales data which we aggregate to daily sales and then build a regression pipeline with calendar, lag and rolling features.

Key steps implemented:

Load raw order-level CSV and aggregate to daily sales.

Exploratory Data Analysis (EDA) — visualize trends and distributions.

Feature engineering: calendar features, lag features, rolling statistics.

Leakage-safe preprocessing: chronological train/val/test split, scaling.

Baselines: naive lag-1 forecasting and Ridge regression.

Neural network model (MLPRegressor) with hyperparameter tuning via time-series cross-validation.

Final evaluation on held-out test set; metrics: MAE, RMSE, R², MAPE.

Saving model, figures, and summary metrics for reporting.

📄 Dataset

Dataset used: Superstore / Sales Forecasting — order-level sales data.

Link: https://www.kaggle.com/datasets/rohitsahoo/sales-forecasting

Steps after download:

Rename / move the CSV to data/raw/train.csv in the project directory.

The code will aggregate orders per day to build a daily sales time series.

🗂 Project Structure
ecommerce-sales-forecasting-superstore/
│
├── data/
│   ├── raw/
│   │   └── train.csv                 
│   └── processed/                   
├── figures/                        
│
├── models/                         
│
├── src/                             
│   ├── data_load.py
│   ├── eda.py
│   ├── features.py
│   ├── preprocess.py
│   ├── baselines.py
│   ├── model_mlp.py
│   ├── evaluate.py
│   └── main.py
│
├── requirements.txt                
├── .gitignore
└── README.md                        

⚙️ Environment & Setup

Clone or copy this repository.

Create & activate a virtual environment:

python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Unix / MacOS:
source .venv/bin/activate


Install dependencies:

pip install -r requirements.txt


Place the dataset CSV at: data/raw/train.csv.

▶️ How to Run

To run the full pipeline (EDA + feature engineering + modeling + evaluation):

python src/main.py --data_path data/raw/train.csv --run_eda

Results (figures, model, summary metrics) and processed data will be saved automatically.

📊 Output & Results

After running, you’ll get:

data/processed/processed_features.csv — final features + target

models/best_model.joblib — trained MLP model

Figures in figures/:

Trend plot, histograms, distribution plots

Predicted vs Actual, residuals histogram & scatter

figures/summary_metrics.csv — performance summary (naive, Ridge, MLP)

Example Metrics (sample run)
Model	MAE	RMSE	R²	MAPE (%)
Naive (lag-1)	~830.42	~1911.75	–0.556	—
Ridge (val)	~598.87	~945.26	~0.619	—
MLP (test)	~832.43	~1170.99	–0.103	~192.7%

Note: Performance may vary depending on preprocessing, hyperparameters, and data splits. High volatility is expected when aggregating retail order data to daily sales.

🔧 Design Choices & Feature Engineering

Aggregated order-level data to daily sales to create a regular time series.

Calendar features: day of week, month, week-of-year, is weekend, month-start, month-end.

Lag features (1, 7, 14 days) to capture autocorrelation.

Rolling window features (7, 14, 28 days) — mean, standard deviation, median — to capture trends & volatility.

Leakage-safe: train/val/test split happens after feature engineering; no shuffling.

Baselines to benchmark model improvements.

TimeSeriesSplit in cross-validation for temporal robustness.

MLPRegressor inside scikit-learn pipeline with preprocessing (imputation + scaling).

⚠️ Known Limitations & Risks

Dataset is order-level and aggregated to daily sales → many days may have zero orders → high variance.

Sales may be sporadic (high spikes) → MLP may struggle to generalize.

No external data (holidays, promotions, seasonality beyond calendar) → model may underperform.

R² may be negative due to noisy data — expected for daily aggregated retail sales.

For a production-grade model, consider:

Adding exogenous features (holidays, promotions, marketing campaigns)

Smoothing (rolling averages), outlier handling, or modeling at weekly granularity

Using more advanced models: tree-based, ensembles, time-series models (ARIMA / Prophet), or deep learning