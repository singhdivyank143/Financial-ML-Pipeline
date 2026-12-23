
"""
Financial Time-Series Prediction Project
Module: Multilayer Perceptron (MLP)

A PyTorch neural network for next-day stock price prediction.
Supports NVIDIA GPU training when CUDA is available.
"""

from pathlib import Path
import argparse
import copy
import logging
import random

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

from torch.utils.data import TensorDataset, DataLoader


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

SEED = 42
TEST_RATIO = 0.20
VALIDATION_RATIO = 0.10

BATCH_SIZE = 32
LEARNING_RATE = 0.001
MAX_EPOCHS = 100
PATIENCE = 12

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
# 2. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 3. LOGGING
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# 4. REPRODUCIBILITY
# --------------------------------------------------

def set_seed(seed=SEED):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------
# 5. NEURAL NETWORK ARCHITECTURE
# --------------------------------------------------

class StockMLP(nn.Module):

    def __init__(self, input_size):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_size, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 1)
        )

    def forward(self, x):

        return self.network(x)


# --------------------------------------------------
# 6. LOAD DATA
# --------------------------------------------------

def load_data(ticker):

    file_path = DATA_DIR / f"{ticker}_processed.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Processed file not found: {file_path}"
        )

    data = pd.read_csv(
        file_path,
        index_col="Date",
        parse_dates=True
    )

    data = data.sort_index()

    return data


# --------------------------------------------------
# 7. PREPARE DATA AND CHRONOLOGICAL SPLITS
# --------------------------------------------------

def prepare_data(data):

    X = data[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y = data[TARGET_COLUMN].to_numpy(dtype=np.float32)

    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Dataset contains invalid numerical values.")

    total_samples = len(X)

    test_start = int(total_samples * (1 - TEST_RATIO))

    # Reserve the last part of the training period for validation.
    validation_start = int(test_start * (1 - VALIDATION_RATIO))

    X_train_raw = X[:validation_start]
    X_validation_raw = X[validation_start:test_start]
    X_test_raw = X[test_start:]

    y_train = y[:validation_start]
    y_validation = y[validation_start:test_start]
    y_test = y[test_start:]

    # Fit the scaler using training data only.
    # Fit the feature scaler using training data only.
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train_raw)

    X_validation = scaler.transform(X_validation_raw)

    X_test = scaler.transform(X_test_raw)

    # Fit a separate scaler for the target variable.
    y_scaler = StandardScaler()

    y_train_scaled = y_scaler.fit_transform(
        y_train.reshape(-1, 1)
    ).astype(np.float32)

    y_validation_scaled = y_scaler.transform(
        y_validation.reshape(-1, 1)
    ).astype(np.float32)

    # Keep test targets in their original price scale.
    # We will convert model predictions back to this scale.

    return (
        X_train,
        X_validation,
        X_test,
        y_train_scaled,
        y_validation_scaled,
        y_test,
        scaler,
        y_scaler,
        test_start
    )


# --------------------------------------------------
# 8. CONVERT DATA INTO PYTORCH TENSORS
# --------------------------------------------------

def create_dataloaders(
    X_train,
    X_validation,
    y_train,
    y_validation
):

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)

    y_train_tensor = torch.tensor(
        y_train.reshape(-1, 1),
        dtype=torch.float32
    )

    X_validation_tensor = torch.tensor(
        X_validation,
        dtype=torch.float32
    )

    y_validation_tensor = torch.tensor(
        y_validation.reshape(-1, 1),
        dtype=torch.float32
    )

    training_dataset = TensorDataset(
        X_train_tensor,
        y_train_tensor
    )

    training_loader = DataLoader(
        training_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    validation_dataset = TensorDataset(
        X_validation_tensor,
        y_validation_tensor
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return training_loader, validation_loader


# --------------------------------------------------
# 9. TRAINING FUNCTION WITH EARLY STOPPING
# --------------------------------------------------

def train_model(
    model,
    training_loader,
    validation_loader,
    device
):

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_validation_loss = float("inf")

    best_weights = copy.deepcopy(model.state_dict())

    epochs_without_improvement = 0

    history = []

    for epoch in range(MAX_EPOCHS):

        # Training mode.
        model.train()

        training_loss = 0.0

        for features, targets in training_loader:

            features = features.to(device)

            targets = targets.to(device)

            optimizer.zero_grad()

            predictions = model(features)

            loss = criterion(predictions, targets)

            loss.backward()

            optimizer.step()

            training_loss += loss.item() * len(features)

        training_loss /= len(training_loader.dataset)

        # Validation mode.
        model.eval()

        validation_loss = 0.0

        with torch.no_grad():

            for features, targets in validation_loader:

                features = features.to(device)

                targets = targets.to(device)

                predictions = model(features)

                loss = criterion(predictions, targets)

                validation_loss += loss.item() * len(features)

        validation_loss /= len(validation_loader.dataset)

        history.append({
            "epoch": epoch + 1,
            "training_loss": training_loss,
            "validation_loss": validation_loss
        })

        logger.info(
            "Epoch %d/%d | Training Loss: %.6f | Validation Loss: %.6f",
            epoch + 1,
            MAX_EPOCHS,
            training_loss,
            validation_loss
        )

        # Save the best model based on validation performance.
        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss

            best_weights = copy.deepcopy(model.state_dict())

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        # Stop when validation loss stops improving.
        if epochs_without_improvement >= PATIENCE:

            logger.info("Early stopping triggered.")

            break

    model.load_state_dict(best_weights)

    return model, history


# --------------------------------------------------
# 10. EVALUATION
# --------------------------------------------------

def evaluate_model(actual, predicted, current_close):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(mean_squared_error(actual, predicted))

    actual_direction = np.asarray(actual) > np.asarray(current_close)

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
# 11. MAIN PIPELINE
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Train a PyTorch MLP stock prediction model."
    )

    parser.add_argument(
        "--ticker",
        type=str,
        default="MSFT"
    )

    args = parser.parse_args()

    ticker = args.ticker.upper().strip()

    set_seed()

    try:

        # Automatically select GPU when available.
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        logger.info("Selected device: %s", device)

        if device.type == "cuda":

            logger.info(
                "GPU detected: %s",
                torch.cuda.get_device_name(0)
            )

        data = load_data(ticker)

        (
            X_train,
            X_validation,
            X_test,
            y_train_scaled,
            y_validation_scaled,
            y_test,
            scaler,
            y_scaler,
            test_start
        ) = prepare_data(data)

        logger.info("Training observations: %d", len(X_train))

        logger.info("Validation observations: %d", len(X_validation))

        logger.info("Testing observations: %d", len(X_test))

        training_loader, validation_loader = create_dataloaders(
            X_train,
            X_validation,
            y_train_scaled,
            y_validation_scaled
        )

        model = StockMLP(
            input_size=len(FEATURE_COLUMNS)
        ).to(device)

        logger.info("Starting MLP training.")

        model, history = train_model(
            model,
            training_loader,
            validation_loader,
            device
        )

        # Generate predictions on the untouched test set.
        model.eval()

        X_test_tensor = torch.tensor(
            X_test,
            dtype=torch.float32
        ).to(device)

        with torch.no_grad():

            predictions_scaled = (
                model(X_test_tensor)
                .cpu()
                .numpy()
                .reshape(-1, 1)
            )

        # Convert standardized predictions into actual stock prices.
        predictions = y_scaler.inverse_transform(
            predictions_scaled
        ).flatten()

        # Get the current closing prices for the test period.
        current_close = data["Close"].iloc[test_start:].to_numpy()

        # Actual target prices are already in their original scale.
        actual = y_test

        # Evaluate the MLP.
        model_metrics = evaluate_model(
            actual,
            predictions,
            current_close
        )

        # Naive prediction: tomorrow's price equals today's price.
        naive_predictions = current_close

        naive_metrics = evaluate_model(
            actual,
            naive_predictions,
            current_close
        )

        # Save model weights.
        model_file = MODEL_DIR / f"{ticker}_mlp.pth"

        torch.save(model.state_dict(), model_file)

        # Save the input feature scaler.
        scaler_file = MODEL_DIR / f"{ticker}_mlp_scaler.joblib"

        joblib.dump(scaler, scaler_file)

        # Save the target scaler.
        target_scaler_file = MODEL_DIR / f"{ticker}_mlp_target_scaler.joblib"

        joblib.dump(y_scaler, target_scaler_file)

        # Save training history.
        history_file = MODEL_DIR / f"{ticker}_mlp_history.csv"

        pd.DataFrame(history).to_csv(
            history_file,
            index=False
        )

        # Save test predictions.
        results = pd.DataFrame(
            {
                "Current_Close": current_close,
                "Actual_Next_Day_Close": actual,
                "Predicted_Next_Day_Close": predictions,
                "Naive_Prediction": naive_predictions
            },
            index=data.index[test_start:]
        )

        results_file = DATA_DIR / f"{ticker}_mlp_predictions.csv"

        results.to_csv(results_file)

        print("\n========== MLP RESULTS ==========")

        print("\nModel metrics:")

        for metric, value in model_metrics.items():

            print(f"{metric}: {value:.4f}")

        print("\nNaive baseline metrics:")

        for metric, value in naive_metrics.items():

            print(f"{metric}: {value:.4f}")

        print("\nSaved model:", model_file)

        print("Saved target scaler:", target_scaler_file)

        print("Saved training history:", history_file)

        print("Saved predictions:", results_file)

    except Exception as error:

        logger.exception("MLP training failed: %s", error)


if __name__ == "__main__":
    main()
