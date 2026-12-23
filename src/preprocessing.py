
"""
Financial Time-Series Prediction Project
Module: Data Preprocessing and Feature Engineering
"""

from pathlib import Path
import argparse
import logging

import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOGGING
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# 3. LOAD RAW DATA
# --------------------------------------------------

def load_data(ticker: str) -> pd.DataFrame:

    ticker = ticker.upper().strip()

    file_path = RAW_DATA_DIR / f"{ticker}_historical.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {file_path}"
        )

    data = pd.read_csv(
        file_path,
        index_col="Date",
        parse_dates=True
    )

    data = data.sort_index()

    logger.info("Loaded %s records for %s", len(data), ticker)

    return data


# --------------------------------------------------
# 4. FEATURE ENGINEERING
# --------------------------------------------------

def create_features(data: pd.DataFrame) -> pd.DataFrame:

    data = data.copy()

    required_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]

    if not all(column in data.columns for column in required_columns):
        raise ValueError("The dataset is missing required OHLCV columns.")

    # Daily percentage return.
    data["Daily_Return"] = data["Close"].pct_change()

    # Moving averages.
    data["MA_5"] = data["Close"].rolling(window=5).mean()

    data["MA_10"] = data["Close"].rolling(window=10).mean()

    data["MA_20"] = data["Close"].rolling(window=20).mean()

    # Rolling volatility of daily returns.
    data["Volatility_10"] = (
        data["Daily_Return"].rolling(window=10).std()
    )

    # Difference between daily high and low.
    data["High_Low_Range"] = (
        data["High"] - data["Low"]
    )

    # Difference between opening and closing price.
    data["Open_Close_Change"] = (
        data["Close"] - data["Open"]
    )

    # Percentage change in volume.
    data["Volume_Change"] = data["Volume"].pct_change()

    # Prediction target: next trading day's closing price.
    data["Next_Day_Close"] = data["Close"].shift(-1)

    return data


# --------------------------------------------------
# 5. CLEAN DATA
# --------------------------------------------------

def clean_data(data: pd.DataFrame) -> pd.DataFrame:

    original_rows = len(data)

    # Replace infinite values with missing values.
    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Remove rows with missing feature or target values.
    data = data.dropna()

    removed_rows = original_rows - len(data)

    logger.info("Removed %d incomplete rows", removed_rows)

    if data.empty:
        raise ValueError("No data remains after preprocessing.")

    return data


# --------------------------------------------------
# 6. SAVE PROCESSED DATA
# --------------------------------------------------

def save_processed_data(
    data: pd.DataFrame,
    ticker: str
) -> Path:

    output_file = (
        PROCESSED_DATA_DIR /
        f"{ticker.upper()}_processed.csv"
    )

    data.to_csv(output_file, index=True)

    logger.info("Processed data saved to: %s", output_file)

    return output_file


# --------------------------------------------------
# 7. MAIN PROGRAM
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Preprocess historical financial data."
    )

    parser.add_argument(
        "--ticker",
        type=str,
        default="AAPL",
        help="Stock symbol, for example AAPL or MSFT."
    )

    args = parser.parse_args()

    try:

        raw_data = load_data(args.ticker)

        featured_data = create_features(raw_data)

        processed_data = clean_data(featured_data)

        output_file = save_processed_data(
            processed_data,
            args.ticker
        )

        print("\n========== PREPROCESSING COMPLETE ==========")

        print("\nDataset preview:")

        print(processed_data.head())

        print("\nDataset shape:")

        print(processed_data.shape)

        print("\nAvailable features:")

        print(processed_data.columns.tolist())

        print("\nSaved file:")

        print(output_file)

    except Exception as error:

        logger.exception("Preprocessing failed: %s", error)


if __name__ == "__main__":
    main()
