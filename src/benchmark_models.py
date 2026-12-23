
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_FILE = DATA_DIR / "benchmark_results.csv"


# --------------------------------------------------
# 2. Metric calculation functions
# --------------------------------------------------

def calculate_mae(actual, predicted):
    return float(np.mean(np.abs(actual - predicted)))


def calculate_rmse(actual, predicted):
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def calculate_directional_accuracy(actual, predicted, current):
    actual_direction = np.sign(actual - current)
    predicted_direction = np.sign(predicted - current)

    return float(
        np.mean(actual_direction == predicted_direction) * 100
    )


def load_csv(filename):
    file_path = DATA_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {file_path}"
        )

    return pd.read_csv(file_path)


# --------------------------------------------------
# 3. Benchmark price prediction models
# --------------------------------------------------

def benchmark_price_model(
    ticker,
    model_name,
    filename,
    prediction_column,
    naive_column
):
    df = load_csv(filename)

    required_columns = [
        "Actual_Next_Day_Close",
        prediction_column,
        naive_column
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"{filename} is missing column: {column}"
            )

    actual = pd.to_numeric(
        df["Actual_Next_Day_Close"]
    ).to_numpy()

    predicted = pd.to_numeric(
        df[prediction_column]
    ).to_numpy()

    naive = pd.to_numeric(
        df[naive_column]
    ).to_numpy()

    # Today's closing price is the naive prediction.
    current = naive

    model_mae = calculate_mae(actual, predicted)
    model_rmse = calculate_rmse(actual, predicted)

    naive_mae = calculate_mae(actual, naive)
    naive_rmse = calculate_rmse(actual, naive)

    model_direction = calculate_directional_accuracy(
        actual, predicted, current
    )

    naive_direction = calculate_directional_accuracy(
        actual, naive, current
    )

    improvement = (
        (naive_mae - model_mae) / naive_mae * 100
        if naive_mae != 0 else 0
    )

    return {
        "Ticker": ticker,
        "Model": model_name,
        "Task": "Next-day price prediction",
        "MAE": model_mae,
        "RMSE": model_rmse,
        "Directional_Accuracy_Percent": model_direction,
        "Naive_MAE": naive_mae,
        "Naive_RMSE": naive_rmse,
        "Naive_Directional_Accuracy_Percent": np.nan,
        "MAE_Improvement_Percent": improvement
    }


# --------------------------------------------------
# 4. Benchmark return prediction model
# --------------------------------------------------

def benchmark_return_model(ticker):
    filename = f"{ticker}_lstm_returns_predictions.csv"
    df = load_csv(filename)

    required_columns = [
        "Current_Close",
        "Actual_Return",
        "Predicted_Return",
        "Actual_Next_Day_Close",
        "Predicted_Next_Day_Close"
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"{filename} is missing column: {column}"
            )

    actual_return = pd.to_numeric(
        df["Actual_Return"]
    ).to_numpy()

    predicted_return = pd.to_numeric(
        df["Predicted_Return"]
    ).to_numpy()

    current_close = pd.to_numeric(
        df["Current_Close"]
    ).to_numpy()

    # Zero-return baseline predicts no price change.
    zero_return = np.zeros_like(actual_return)

    return_mae = calculate_mae(
        actual_return, predicted_return
    )

    return_rmse = calculate_rmse(
        actual_return, predicted_return
    )

    zero_mae = calculate_mae(
        actual_return, zero_return
    )

    zero_rmse = calculate_rmse(
        actual_return, zero_return
    )

    return_direction = float(
        np.mean(
            np.sign(actual_return) ==
            np.sign(predicted_return)
        ) * 100
    )

    return_improvement = (
        (zero_mae - return_mae) / zero_mae * 100
        if zero_mae != 0 else 0
    )

    return_result = {
        "Ticker": ticker,
        "Model": "LSTM Returns",
        "Task": "Next-day return prediction",
        "MAE": return_mae,
        "RMSE": return_rmse,
        "Directional_Accuracy_Percent": return_direction,
        "Naive_MAE": zero_mae,
        "Naive_RMSE": zero_rmse,
        "Naive_Directional_Accuracy_Percent": np.nan,
        "MAE_Improvement_Percent": return_improvement
    }

    # Also evaluate the reconstructed next-day price.
    actual_price = pd.to_numeric(
        df["Actual_Next_Day_Close"]
    ).to_numpy()

    predicted_price = pd.to_numeric(
        df["Predicted_Next_Day_Close"]
    ).to_numpy()

    zero_return_price = current_close

    price_result = {
        "Ticker": ticker,
        "Model": "LSTM Returns",
        "Task": "Next-day price (reconstructed)",
        "MAE": calculate_mae(
            actual_price, predicted_price
        ),
        "RMSE": calculate_rmse(
            actual_price, predicted_price
        ),
        "Directional_Accuracy_Percent":
            calculate_directional_accuracy(
                actual_price,
                predicted_price,
                current_close
            ),
        "Naive_MAE": calculate_mae(
            actual_price, zero_return_price
        ),
        "Naive_RMSE": calculate_rmse(
            actual_price, zero_return_price
        ),
        "Naive_Directional_Accuracy_Percent":
            calculate_directional_accuracy(
                actual_price,
                zero_return_price,
                current_close
            ),
        "MAE_Improvement_Percent": (
            (
                calculate_mae(actual_price, zero_return_price)
                - calculate_mae(actual_price, predicted_price)
            )
            / calculate_mae(actual_price, zero_return_price)
            * 100
            if calculate_mae(
                actual_price, zero_return_price
            ) != 0 else 0
        )
    }

    return [return_result, price_result]


# --------------------------------------------------
# 5. Run all benchmarks
# --------------------------------------------------

def main():

    results = []

    tickers = ["AAPL", "MSFT"]

    for ticker in tickers:

        print(f"\nBenchmarking {ticker}...")

        # Baseline model
        results.append(
            benchmark_price_model(
                ticker,
                "Linear Regression",
                f"{ticker}_baseline_predictions.csv",
                "Predicted_Next_Day_Close",
                "Naive_Prediction"
            )
        )

        # MLP model
        results.append(
            benchmark_price_model(
                ticker,
                "MLP",
                f"{ticker}_mlp_predictions.csv",
                "Predicted_Next_Day_Close",
                "Naive_Prediction"
            )
        )

        # LSTM price model
        results.append(
            benchmark_price_model(
                ticker,
                "LSTM",
                f"{ticker}_lstm_predictions.csv",
                "LSTM_Predicted_Close",
                "Naive_Predicted_Close"
            )
        )

        # LSTM return model
        results.extend(
            benchmark_return_model(ticker)
        )

    # Convert results into a table.
    results_df = pd.DataFrame(results)

    # Save results.
    results_df.to_csv(
        OUTPUT_FILE,
        index=False,
        float_format="%.6f"
    )

    # Display results.
    print("\n" + "=" * 90)
    print("MODEL BENCHMARKING RESULTS")
    print("=" * 90)

    print(
        results_df.round(4).to_string(index=False)
    )

    print("\nBenchmark results saved to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
