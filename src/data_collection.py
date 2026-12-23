
"""
Financial Time-Series Prediction Project
Module: Historical Financial Data Collection

Downloads historical stock market data and saves it
in the project's data/raw directory.
"""

from pathlib import Path
import argparse
import logging

import pandas as pd
import yfinance as yf


# --------------------------------------------------
# 1. PROJECT PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOGGING CONFIGURATION
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# 3. DATA COLLECTION FUNCTION
# --------------------------------------------------

def download_stock_data(
    ticker: str = "AAPL",
    period: str = "5y",
    interval: str = "1d"
) -> pd.DataFrame:

    """
    Download historical stock market data.

    Parameters:
        ticker: Stock symbol, for example AAPL.
        period: Historical duration, for example 5y.
        interval: Data frequency, for example 1d.

    Returns:
        Pandas DataFrame containing historical prices.
    """

    ticker = ticker.strip().upper()

    if not ticker:
        raise ValueError("Ticker symbol cannot be empty.")

    logger.info("Starting data download for %s", ticker)

    stock = yf.Ticker(ticker)

    data = stock.history(
        period=period,
        interval=interval,
        auto_adjust=False,
        actions=True
    )

    if data.empty:
        raise RuntimeError(
            f"No data received for ticker: {ticker}. "
            "Check the symbol or internet connection."
        )

    # Remove timezone information from the index.
    # This makes the date index easier to process consistently.
    if data.index.tz is not None:
        data.index = data.index.tz_localize(None)

    # Remove duplicate trading dates.
    data = data[~data.index.duplicated(keep="first")]

    # Sort records in chronological order.
    data = data.sort_index()

    # Keep the important financial columns.
    required_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise RuntimeError(
            f"Missing expected columns: {missing_columns}"
        )

    # Check for missing values in the important columns.
    missing_values = data[required_columns].isnull().sum()

    logger.info("Missing value summary:\n%s", missing_values)

    # Create a filename based on the stock symbol.
    output_file = RAW_DATA_DIR / f"{ticker}_historical.csv"

    # Save the original downloaded data.
    data.to_csv(output_file, index=True)

    logger.info("Download completed successfully.")
    logger.info("Total records collected: %d", len(data))
    logger.info("Saved dataset to: %s", output_file)

    return data


# --------------------------------------------------
# 4. DISPLAY DATA SUMMARY
# --------------------------------------------------

def display_summary(data: pd.DataFrame) -> None:

    """Display a basic summary of the collected data."""

    print("\n========== DATASET PREVIEW ==========")

    print(data.head())

    print("\n========== DATASET INFORMATION ==========")

    print(data.info())

    print("\n========== STATISTICAL SUMMARY ==========")

    print(data.describe())

    print("\n========== DATASET SHAPE ==========")

    print(data.shape)


# --------------------------------------------------
# 5. MAIN PROGRAM
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Download historical financial data."
    )

    parser.add_argument(
        "--ticker",
        type=str,
        default="AAPL",
        help="Stock symbol, for example AAPL or MSFT."
    )

    parser.add_argument(
        "--period",
        type=str,
        default="5y",
        help="Historical duration, for example 1y or 5y."
    )

    parser.add_argument(
        "--interval",
        type=str,
        default="1d",
        help="Data frequency, for example 1d."
    )

    args = parser.parse_args()

    try:

        historical_data = download_stock_data(
            ticker=args.ticker,
            period=args.period,
            interval=args.interval
        )

        display_summary(historical_data)

    except Exception as error:

        logger.exception("Data collection failed: %s", error)


if __name__ == "__main__":
    main()
