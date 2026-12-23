# Scalable Financial Time-Series Prediction and Experiment Tracking

A reproducible financial machine learning project for historical stock-data analysis, next-day price and return prediction, model benchmarking, GPU-accelerated training, and experiment tracking.

## Overview

This project explores traditional machine learning and deep learning approaches for financial time-series forecasting. It uses historical stock market data to train and evaluate multiple models, compares their performance against a naive baseline, and provides an interactive Streamlit dashboard for analysis.

The experiments currently cover Apple (AAPL) and Microsoft (MSFT).

## Key Features

- Historical financial data collection using Yahoo Finance.
- Feature engineering and preprocessing.
- Linear Regression baseline.
- PyTorch-based Multilayer Perceptron (MLP).
- Long Short-Term Memory (LSTM) price prediction.
- LSTM-based next-day return prediction.
- GPU acceleration with CUDA when available.
- MLflow experiment tracking and artifact logging.
- Model benchmarking using MAE, RMSE, and directional accuracy.
- Comparison against a naive previous-value baseline.
- Interactive Streamlit dashboard.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data processing | NumPy, Pandas |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch |
| Financial data | yfinance |
| Experiment tracking | MLflow |
| Visualization | Streamlit|
| Model persistence | Joblib |

## Project Structure

```text
financial-ml-pipeline/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── src/
│   ├── data_collection.py
│   ├── preprocessing.py
│   ├── train_baseline.py
│   ├── train_mlp.py
│   ├── train_lstm.py
│   ├── train_lstm_returns.py
│   ├── benchmark_models.py
│   └── track_experiments.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Machine Learning Workflow

1. Collect historical stock market data.
2. Preprocess the downloaded data and engineer features.
3. Train baseline and deep learning models.
4. Generate predictions on the test data.
5. Evaluate model performance against a naive baseline.
6. Log experiment metrics and model artifacts with MLflow.
7. Explore benchmark results through the Streamlit dashboard.

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/financial-ml-pipeline.git
cd financial-ml-pipeline
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install a PyTorch build compatible with your system. For NVIDIA GPU acceleration, follow the official PyTorch installation selector:

https://pytorch.org/get-started/locally/

Verify GPU availability:

```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

## Running the Project

### 1. Collect historical data

```bash
python src/data_collection.py --ticker AAPL --period 5y --interval 1d
python src/data_collection.py --ticker MSFT --period 5y --interval 1d
```

### 2. Preprocess data

```bash
python src/preprocessing.py --ticker AAPL
python src/preprocessing.py --ticker MSFT
```

### 3. Train models

Linear Regression:

```bash
python src/train_baseline.py --ticker AAPL
```

MLP:

```bash
python src/train_mlp.py --ticker AAPL
```

LSTM price prediction:

```bash
python src/train_lstm.py --ticker AAPL
```

LSTM return prediction:

```bash
python src/train_lstm_returns.py --ticker AAPL
```

Repeat the training commands with `MSFT` to experiment with the second stock.

### 4. Benchmark models

```bash
python src/benchmark_models.py
```

The script evaluates the available predictions and saves the benchmark results to:

`data/processed/benchmark_results.csv`

### 5. Track experiments with MLflow

```bash
python src/track_experiments.py
```

This script logs the previously generated experiment results and available artifacts to MLflow. Run it after generating the required model and prediction files.

### 6. Launch the dashboard

```bash
streamlit run dashboard/app.py
```

Open:

https://financial-ml-pipeline-h4del6bdqt5oskocxaoe8s.streamlit.app/

The dashboard uses the benchmark results and prediction CSV files in `data/processed/`.

## Dashboard Preview

The project includes an interactive Streamlit dashboard for comparing machine learning models on financial time-series prediction tasks.

![Financial Time-Series Research Dashboard](docs/images/streamlit-dashboard.png)

![Financial Time-Series Research Dashboard](docs/images/actual-vs-predicted.png)

The dashboard provides:
- Model performance metrics (MAE, RMSE and directional accuracy).
- Benchmark comparison against a naive forecasting baseline.
- Actual vs. predicted stock price visualizations.
- Interactive stock and prediction-task selection.
- Experiment tracking through MLflow.

### 7. View MLflow experiments

Start the MLflow UI:

![Financial Time-Series Research Dashboard](docs/images/mlflow-experiments.png)

```bash
mlflow ui --host 127.0.0.1 --port 5000
```

Open:

http://127.0.0.1:5000

## Model Evaluation

The models are evaluated using:

- **MAE:** Mean Absolute Error.
- **RMSE:** Root Mean Squared Error.
- **Directional Accuracy:** Percentage of correctly predicted price movement directions.
- **Naive Baseline:** Uses the previous observed value as the next prediction.

## Experimental Results

The following are the observed results from the current AAPL and MSFT experiments.

| Stock | Model | MAE | RMSE | Directional Accuracy |
|---|---|---:|---:|---:|
| AAPL | Linear Regression | 3.6004 | 4.9214 | 49.39% |
| AAPL | MLP | 6.0060 | 7.4623 | 46.56% |
| AAPL | LSTM | 31.7627 | 40.1032 | 49.80% |
| MSFT | Linear Regression | 7.0534 | 9.8794 | 46.96% |
| MSFT | MLP | 8.4138 | 11.6326 | 48.99% |
| MSFT | LSTM | 8.8313 | 13.0150 | 57.09% |



### LSTM Return Prediction Results

| Stock | Model | Task | MAE | RMSE | Directional Accuracy |
|---|---|---|---:|---:|---:|
| AAPL | LSTM Returns | Next-day return | 0.0119 | 0.0162 | 50.20% |
| MSFT | LSTM Returns | Next-day return | 0.0165 | 0.0232 | 49.80% |


### Initial Observations

The experiments show that more complex models do not necessarily outperform a simple previous-value forecasting baseline.

- Linear Regression was competitive with the tested neural networks.
- MSFT LSTM achieved the highest directional accuracy among the listed price-prediction models.
- AAPL LSTM showed substantially higher prediction error and requires further investigation.
- These results motivate additional feature engineering, model tuning, and evaluation across different market conditions.

Results are specific to the current datasets, configurations, and test period. They should not be interpreted as evidence of profitable trading performance.

## Reproducibility Notes

- Raw historical data is not included in the repository and can be downloaded using the data collection script.
- Processed feature datasets and local MLflow tracking databases are excluded.
- The repository retains selected prediction outputs and model artifacts used by the dashboard and experiment tracking.
- Re-running the workflow may produce different results as market data and software environments change.

## Future Improvements

- Hyperparameter optimization.
- Walk-forward validation.
- Additional financial indicators and feature selection.
- More robust time-series evaluation.
- Experiment comparison across additional stocks.
- Model interpretability and error analysis.
- Portfolio-level evaluation and transaction-cost-aware backtesting.

## Disclaimer

This project is for educational and research purposes only. It does not provide financial advice or guarantee investment returns.

## Author

**Divyank Singh**

Research interests: Machine Learning, Financial Time Series, Deep Learning, Quantitative Research, and Experiment Tracking.
