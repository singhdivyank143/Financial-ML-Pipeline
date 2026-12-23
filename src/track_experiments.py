
import logging
from pathlib import Path

import mlflow


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data" / "processed"

# Store MLflow tracking data inside the project.
mlflow.set_tracking_uri((PROJECT_ROOT / "mlruns").as_uri())

EXPERIMENT_NAME = "Financial-Time-Series-Experiments"

MLFLOW_DB = PROJECT_ROOT / "mlflow.db"

mlflow.set_tracking_uri(
    f"sqlite:///{MLFLOW_DB.as_posix()}"
)
mlflow.set_experiment(EXPERIMENT_NAME)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# 2. EXPERIMENT RESULTS
# --------------------------------------------------

RESULTS = {
    "MSFT": {
        "LinearRegression": {
            "params": {
                "model_type": "Linear Regression",
                "features": 13,
                "split": "Chronological 80/20",
            },
            "metrics": {
                "price_mae": 7.0534,
                "price_rmse": 9.8794,
                "directional_accuracy_pct": 46.9636,
                "naive_price_mae": 6.9774,
                "naive_price_rmse": 9.7893,
                "naive_directional_accuracy_pct": 51.4170,
            },
            "artifacts": [
                ("models/MSFT_linear_regression.joblib", "model"),
                ("data/processed/MSFT_baseline_predictions.csv", "predictions"),
            ],
        },

        "MLP": {
            "params": {
                "model_type": "PyTorch MLP",
                "hidden_layers": "64,32",
                "optimizer": "Adam",
                "loss": "MSELoss",
                "features": 13,
                "seed": 42,
            },
            "metrics": {
                "price_mae": 8.4138,
                "price_rmse": 11.6326,
                "directional_accuracy_pct": 48.9879,
                "naive_price_mae": 6.9774,
                "naive_price_rmse": 9.7893,
                "naive_directional_accuracy_pct": 51.4170,
            },
            "artifacts": [
                ("models/MSFT_mlp.pth", "model"),
                ("models/MSFT_mlp_scaler.joblib", "scalers"),
                ("models/MSFT_mlp_target_scaler.joblib", "scalers"),
                ("models/MSFT_mlp_history.csv", "training_history"),
                ("data/processed/MSFT_mlp_predictions.csv", "predictions"),
            ],
        },

        "LSTM": {
            "params": {
                "model_type": "PyTorch LSTM",
                "sequence_length": 20,
                "hidden_size": 64,
                "optimizer": "Adam",
                "loss": "MSELoss",
                "seed": 42,
            },
            "metrics": {
                "price_mae": 8.8313,
                "price_rmse": 13.0150,
                "directional_accuracy_pct": 57.09,
                "naive_price_mae": 6.9774,
                "naive_price_rmse": 9.7893,
            },
            "artifacts": [
                ("models/MSFT_lstm.pth", "model"),
                ("models/MSFT_lstm_scaler.joblib", "scalers"),
                ("models/MSFT_lstm_target_scaler.joblib", "scalers"),
                ("models/MSFT_lstm_history.csv", "training_history"),
                ("data/processed/MSFT_lstm_predictions.csv", "predictions"),
            ],
        },

        "LSTM_Returns": {
            "params": {
                "model_type": "PyTorch LSTM Return Prediction",
                "sequence_length": 20,
                "hidden_size": 64,
                "optimizer": "Adam",
                "loss": "MSELoss",
                "seed": 42,
                "target": "Next-day percentage return",
            },
            "metrics": {
                "return_mae": 0.016518,
                "return_rmse": 0.023227,
                "directional_accuracy_pct": 49.80,
                "zero_return_mae": 0.015692,
                "zero_return_rmse": 0.022317,
                "price_mae": 7.2938,
                "price_rmse": 10.1565,
            },
            "artifacts": [
                ("models/MSFT_lstm_returns.pth", "model"),
                ("models/MSFT_lstm_returns_scaler.joblib", "scalers"),
                ("models/MSFT_lstm_returns_target_scaler.joblib", "scalers"),
                ("models/MSFT_lstm_returns_history.csv", "training_history"),
                ("data/processed/MSFT_lstm_returns_predictions.csv", "predictions"),
            ],
        },
    },

    "AAPL": {
        "LinearRegression": {
            "params": {
                "model_type": "Linear Regression",
                "features": 13,
                "split": "Chronological 80/20",
            },
            "metrics": {
                "price_mae": 3.6004,
                "price_rmse": 4.9214,
                "directional_accuracy_pct": 49.3927,
                "naive_price_mae": 3.5650,
                "naive_price_rmse": 4.8670,
                "naive_directional_accuracy_pct": 48.9879,
            },
            "artifacts": [
                ("models/AAPL_linear_regression.joblib", "model"),
                ("data/processed/AAPL_baseline_predictions.csv", "predictions"),
            ],
        },

        "MLP": {
            "params": {
                "model_type": "PyTorch MLP",
                "hidden_layers": "64,32",
                "optimizer": "Adam",
                "loss": "MSELoss",
                "features": 13,
                "seed": 42,
            },
            "metrics": {
                "price_mae": 6.0060,
                "price_rmse": 7.4623,
                "directional_accuracy_pct": 46.5587,
                "naive_price_mae": 3.5650,
                "naive_price_rmse": 4.8670,
                "naive_directional_accuracy_pct": 48.9879,
            },
            "artifacts": [
                ("models/AAPL_mlp.pth", "model"),
                ("models/AAPL_mlp_scaler.joblib", "scalers"),
                ("models/AAPL_mlp_target_scaler.joblib", "scalers"),
                ("models/AAPL_mlp_history.csv", "training_history"),
                ("data/processed/AAPL_mlp_predictions.csv", "predictions"),
            ],
        },

        "LSTM": {
            "params": {
                "model_type": "PyTorch LSTM",
                "sequence_length": 20,
                "hidden_size": 64,
                "optimizer": "Adam",
                "loss": "MSELoss",
                "seed": 42,
            },
            "metrics": {
                "price_mae": 31.7627,
                "price_rmse": 40.1032,
                "directional_accuracy_pct": 49.80,
                "naive_price_mae": 3.5650,
                "naive_price_rmse": 4.8670,
            },
            "artifacts": [
                ("models/AAPL_lstm.pth", "model"),
                ("models/AAPL_lstm_scaler.joblib", "scalers"),
                ("models/AAPL_lstm_target_scaler.joblib", "scalers"),
                ("models/AAPL_lstm_history.csv", "training_history"),
                ("data/processed/AAPL_lstm_predictions.csv", "predictions"),
            ],
        },

        "LSTM_Returns": {
            "params": {
                "model_type": "PyTorch LSTM Return Prediction",
                "sequence_length": 20,
                "hidden_size": 64,
                "optimizer": "Adam",
                "loss": "MSELoss",
                "seed": 42,
                "target": "Next-day percentage return",
            },
            "metrics": {
                "return_mae": 0.011860,
                "return_rmse": 0.016242,
                "directional_accuracy_pct": 50.20,
                "zero_return_mae": 0.011796,
                "zero_return_rmse": 0.016102,
                "price_mae": 3.5631,
                "price_rmse": 4.8967,
            },
            "artifacts": [
                ("models/AAPL_lstm_returns.pth", "model"),
                ("models/AAPL_lstm_returns_scaler.joblib", "scalers"),
                ("models/AAPL_lstm_returns_target_scaler.joblib", "scalers"),
                ("models/AAPL_lstm_returns_history.csv", "training_history"),
                ("data/processed/AAPL_lstm_returns_predictions.csv", "predictions"),
            ],
        },
    },
}


# --------------------------------------------------
# 3. LOG ONE EXPERIMENT
# --------------------------------------------------

def log_experiment(ticker, model_name, experiment):

    with mlflow.start_run(
        run_name=f"{ticker}_{model_name}"
    ):

        # Record model configuration.
        mlflow.log_params(experiment["params"])

        # Record stock ticker and experiment name.
        mlflow.set_tag("ticker", ticker)
        mlflow.set_tag("experiment", model_name)
        mlflow.set_tag("result_type", "previously_completed_run")

        # Record evaluation metrics.
        mlflow.log_metrics(experiment["metrics"])

        # Upload model and result files.
        for relative_path, artifact_folder in experiment["artifacts"]:

            file_path = PROJECT_ROOT / relative_path

            if file_path.exists():
                mlflow.log_artifact(
                    str(file_path),
                    artifact_path=artifact_folder
                )
                logger.info("Logged artifact: %s", relative_path)

            else:
                logger.warning("File not found: %s", relative_path)

        logger.info(
            "MLflow run completed: %s - %s",
            ticker,
            model_name
        )


# --------------------------------------------------
# 4. MAIN FUNCTION
# --------------------------------------------------

def main():

    logger.info("Starting MLflow experiment tracking.")

    for ticker, models in RESULTS.items():

        for model_name, experiment in models.items():

            log_experiment(
                ticker,
                model_name,
                experiment
            )

    logger.info("All experiment results logged successfully.")
    logger.info("Experiment name: %s", EXPERIMENT_NAME)
    logger.info("Tracking directory: %s", PROJECT_ROOT / "mlruns")


if __name__ == "__main__":
    main()
