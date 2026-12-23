
"""
Financial Time-Series Prediction Project
Module: Linear Regression Baseline Model

Trains a Linear Regression model to predict
the next trading day's closing price.
"""

from pathlib import Path
import argparse
import logging

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

MODELS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOGGING CONFIGURATION
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# 3. SELECT INPUT FEATURES
# --------------------------------------------------

FEATURE_COLUMNS = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "Daily_Return",
    "MA_5",
    "MA_10",
    "MA_20",
    "Volatility_10",
    "High_Low_Range",
    "Open_Close_Change",
    "Volume_Change"
]

TARGET_COLUMN = "Next_Day_Close"


# --------------------------------------------------
# 4. LOAD PROCESSED DATA
# --------------------------------------------------

def load_dataset(ticker: str) -> pd.DataFrame:

    ticker = ticker.upper().strip()

    file_path = (
        PROCESSED_DATA_DIR /
        f"{ticker}_processed.csv"
    )

    if not file_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {file_path}"
        )

    data = pd.read_csv(
        file_path,
        index_col="Date",
        parse_dates=True
    )

    data = data.sort_index()

    logger.info(
        "Loaded %d observations for %s",
        len(data),
        ticker
    )

    return data


# --------------------------------------------------
# 5. PREPARE INPUTS AND TARGET
# --------------------------------------------------

def prepare_data(data: pd.DataFrame):

    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    X = data[FEATURE_COLUMNS].copy()

    y = data[TARGET_COLUMN].copy()

    # Make sure all model inputs and targets are valid.
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Input features contain invalid values.")

    if not np.isfinite(y.to_numpy()).all():
        raise ValueError("Target contains invalid values.")

    return X, y


# --------------------------------------------------
# 6. CHRONOLOGICAL TRAIN-TEST SPLIT
# --------------------------------------------------

def chronological_split(X, y, data):

    split_index = int(len(X) * 0.80)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    current_close_test = data["Close"].iloc[split_index:]

    logger.info("Training observations: %d", len(X_train))
    logger.info("Testing observations: %d", len(X_test))

    logger.info(
        "Training period: %s to %s",
        X_train.index.min(),
        X_train.index.max()
    )

    logger.info(
        "Testing period: %s to %s",
        X_test.index.min(),
        X_test.index.max()
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        current_close_test
    )


# --------------------------------------------------
# 7. TRAIN LINEAR REGRESSION
# --------------------------------------------------

def train_model(X_train, y_train):

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression())
    ])

    model.fit(X_train, y_train)

    logger.info("Linear Regression training completed.")

    return model


# --------------------------------------------------
# 8. EVALUATION METRICS
# --------------------------------------------------

def calculate_metrics(
    actual,
    predicted,
    current_close
):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    actual_direction = (
        np.asarray(actual) > np.asarray(current_close)
    )

    predicted_direction = (
        np.asarray(predicted) > np.asarray(current_close)
    )

    directional_accuracy = np.mean(
        actual_direction == predicted_direction
    ) * 100

    return {
        "MAE": mae,
        "RMSE": rmse,
        "Directional_Accuracy": directional_accuracy
    }


# --------------------------------------------------
# 9. MAIN TRAINING PIPELINE
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Train a Linear Regression baseline."
    )

    parser.add_argument(
        "--ticker",
        type=str,
        default="AAPL",
        help="Stock ticker symbol."
    )

    args = parser.parse_args()

    try:

        ticker = args.ticker.upper().strip()

        # Load processed dataset.
        data = load_dataset(ticker)

        # Prepare features and target.
        X, y = prepare_data(data)

        # Split chronologically.
        (
            X_train,
            X_test,
            y_train,
            y_test,
            current_close_test
        ) = chronological_split(X, y, data)

        # Train model.
        model = train_model(X_train, y_train)

        # Generate predictions.
        predictions = model.predict(X_test)

        # Evaluate the trained model.
        model_metrics = calculate_metrics(
            y_test,
            predictions,
            current_close_test
        )

        # Compare against a naive baseline:
        # tomorrow's price = today's closing price.
        naive_predictions = current_close_test.to_numpy()

        naive_metrics = calculate_metrics(
            y_test,
            naive_predictions,
            current_close_test
        )

        # Save trained model.
        model_file = MODELS_DIR / f"{ticker}_linear_regression.joblib"

        joblib.dump(model, model_file)

        # Save test predictions.
        results = pd.DataFrame(
            {
                "Current_Close": current_close_test,
                "Actual_Next_Day_Close": y_test,
                "Predicted_Next_Day_Close": predictions,
                "Naive_Prediction": naive_predictions
            },
            index=X_test.index
        )

        results_file = (
            PROCESSED_DATA_DIR /
            f"{ticker}_baseline_predictions.csv"
        )

        results.to_csv(results_file)

        # Display evaluation.
        print("\n========== LINEAR REGRESSION RESULTS ==========")

        print("\nModel metrics:")

        for metric, value in model_metrics.items():
            print(f"{metric}: {value:.4f}")

        print("\nNaive baseline metrics:")

        for metric, value in naive_metrics.items():
            print(f"{metric}: {value:.4f}")

        print("\nPrediction preview:")

        print(results.head())

        print("\nSaved model:", model_file)

        print("Saved predictions:", results_file)

    except Exception as error:

        logger.exception("Model training failed: %s", error)


if __name__ == "__main__":
    main()
