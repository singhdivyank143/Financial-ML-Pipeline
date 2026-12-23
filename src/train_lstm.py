
import argparse
import copy
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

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
    "Volume_Change",
]

TARGET_COLUMN = "Next_Day_Close"

SEQUENCE_LENGTH = 20
BATCH_SIZE = 32
HIDDEN_SIZE = 64
LEARNING_RATE = 0.001
MAX_EPOCHS = 100
PATIENCE = 12

TEST_RATIO = 0.20
VALIDATION_RATIO = 0.10

RANDOM_SEED = 42


# --------------------------------------------------
# 2. LOGGING AND REPRODUCIBILITY
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


def set_seed(seed=RANDOM_SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------
# 3. LSTM MODEL
# --------------------------------------------------

class StockLSTM(nn.Module):

    def __init__(self, input_size, hidden_size=HIDDEN_SIZE):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )

        self.fc1 = nn.Linear(hidden_size, 32)
        self.relu = nn.ReLU()
        self.output = nn.Linear(32, 1)

    def forward(self, x):

        # Process the complete input sequence.
        _, (hidden_state, _) = self.lstm(x)

        # Select the final hidden state.
        last_hidden = hidden_state[-1]

        # Pass it through the fully connected layers.
        x = self.fc1(last_hidden)
        x = self.relu(x)

        return self.output(x)


# --------------------------------------------------
# 4. LOAD AND PREPARE DATA
# --------------------------------------------------

def prepare_sequences(ticker):

    file_path = DATA_DIR / f"{ticker}_processed.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Processed data not found: {file_path}. "
            f"Run preprocessing.py first."
        )

    data = pd.read_csv(file_path, index_col=0, parse_dates=True)
    data = data.sort_index()

    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in processed data: {missing_columns}"
        )

    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=required_columns)

    if len(data) <= SEQUENCE_LENGTH + 10:
        raise ValueError("Not enough rows to create LSTM sequences.")

    X = data[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y = data[TARGET_COLUMN].to_numpy(dtype=np.float32)

    # Chronological split boundaries.
    test_start = int(len(data) * (1 - TEST_RATIO))

    validation_start = int(
        test_start * (1 - VALIDATION_RATIO)
    )

    # Fit the feature scaler using training-period rows only.
    feature_scaler = StandardScaler()
    feature_scaler.fit(X[:validation_start])

    X_scaled = feature_scaler.transform(X).astype(np.float32)

    # Create sequences. Each sequence contains 20 consecutive days.
    sequences = []
    targets = []
    end_indices = []

    for end_index in range(SEQUENCE_LENGTH - 1, len(data)):

        start_index = end_index - SEQUENCE_LENGTH + 1

        sequence = X_scaled[start_index:end_index + 1]

        sequences.append(sequence)
        targets.append(y[end_index])
        end_indices.append(end_index)

    sequences = np.asarray(sequences, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.float32)
    end_indices = np.asarray(end_indices)

    # Assign sequences according to the date of their target.
    train_mask = end_indices < validation_start

    validation_mask = (
        (end_indices >= validation_start)
        & (end_indices < test_start)
    )

    test_mask = end_indices >= test_start

    X_train = sequences[train_mask]
    X_validation = sequences[validation_mask]
    X_test = sequences[test_mask]

    y_train = targets[train_mask]
    y_validation = targets[validation_mask]
    y_test = targets[test_mask]

    # Fit target scaler using training targets only.
    target_scaler = StandardScaler()

    y_train_scaled = target_scaler.fit_transform(
        y_train.reshape(-1, 1)
    ).astype(np.float32)

    y_validation_scaled = target_scaler.transform(
        y_validation.reshape(-1, 1)
    ).astype(np.float32)

    logger.info("Data preparation completed.")
    logger.info(f"Training sequences: {len(X_train)}")
    logger.info(f"Validation sequences: {len(X_validation)}")
    logger.info(f"Testing sequences: {len(X_test)}")
    logger.info(f"Sequence shape: {X_train.shape[1:]}")

    return (
        X_train,
        X_validation,
        X_test,
        y_train_scaled,
        y_validation_scaled,
        y_test,
        feature_scaler,
        target_scaler,
        test_start,
        data,
    )


# --------------------------------------------------
# 5. CREATE PYTORCH DATALOADERS
# --------------------------------------------------

def create_dataloaders(
    X_train,
    X_validation,
    y_train,
    y_validation,
):

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )

    validation_dataset = TensorDataset(
        torch.tensor(X_validation, dtype=torch.float32),
        torch.tensor(y_validation, dtype=torch.float32),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    return train_loader, validation_loader


# --------------------------------------------------
# 6. TRAINING FUNCTION WITH EARLY STOPPING
# --------------------------------------------------

def train_model(model, train_loader, validation_loader, device):

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    best_validation_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())

    epochs_without_improvement = 0

    history = []

    for epoch in range(MAX_EPOCHS):

        # Training phase.
        model.train()

        training_loss = 0.0

        for batch_X, batch_y in train_loader:

            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()

            predictions = model(batch_X)

            loss = criterion(predictions, batch_y)

            loss.backward()

            optimizer.step()

            training_loss += loss.item() * len(batch_X)

        training_loss /= len(train_loader.dataset)

        # Validation phase.
        model.eval()

        validation_loss = 0.0

        with torch.no_grad():

            for batch_X, batch_y in validation_loader:

                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)

                predictions = model(batch_X)

                loss = criterion(predictions, batch_y)

                validation_loss += loss.item() * len(batch_X)

        validation_loss /= len(validation_loader.dataset)

        history.append({
            "epoch": epoch + 1,
            "training_loss": training_loss,
            "validation_loss": validation_loss,
        })

        logger.info(
            f"Epoch {epoch + 1}/{MAX_EPOCHS} | "
            f"Training Loss: {training_loss:.6f} | "
            f"Validation Loss: {validation_loss:.6f}"
        )

        # Save the best model and check early stopping.
        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss
            best_weights = copy.deepcopy(model.state_dict())

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:

            logger.info("Early stopping triggered.")
            break

    model.load_state_dict(best_weights)

    return model, pd.DataFrame(history)


# --------------------------------------------------
# 7. EVALUATION METRICS
# --------------------------------------------------

def evaluate_predictions(actual, predicted, current_close):

    mae = np.mean(np.abs(actual - predicted))

    rmse = np.sqrt(
        np.mean((actual - predicted) ** 2)
    )

    actual_direction = np.sign(actual - current_close)
    predicted_direction = np.sign(predicted - current_close)

    directional_accuracy = np.mean(
        actual_direction == predicted_direction
    ) * 100

    return mae, rmse, directional_accuracy


# --------------------------------------------------
# 8. MAIN FUNCTION
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Train an LSTM model for financial time-series prediction."
    )

    parser.add_argument(
        "--ticker",
        type=str,
        default="AAPL",
        help="Stock ticker, for example AAPL or MSFT.",
    )

    args = parser.parse_args()

    ticker = args.ticker.upper()

    set_seed()

    # Select GPU if available.
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    logger.info(f"Selected device: {device}")

    if device.type == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

    # Prepare sequences.
    (
        X_train,
        X_validation,
        X_test,
        y_train_scaled,
        y_validation_scaled,
        y_test,
        feature_scaler,
        target_scaler,
        test_start,
        data,
    ) = prepare_sequences(ticker)

    # Create DataLoaders.
    train_loader, validation_loader = create_dataloaders(
        X_train,
        X_validation,
        y_train_scaled,
        y_validation_scaled,
    )

    # Initialize the model.
    model = StockLSTM(
        input_size=len(FEATURE_COLUMNS),
        hidden_size=HIDDEN_SIZE,
    ).to(device)

    logger.info("Starting LSTM training.")

    model, history = train_model(
        model,
        train_loader,
        validation_loader,
        device,
    )

    # Generate predictions on the test set.
    model.eval()

    X_test_tensor = torch.tensor(
        X_test,
        dtype=torch.float32,
    ).to(device)

    with torch.no_grad():

        predictions_scaled = model(
            X_test_tensor
        ).cpu().numpy()

    # Convert predictions back to actual stock-price scale.
    predictions = target_scaler.inverse_transform(
        predictions_scaled
    ).flatten()

    # Current close prices for directional comparison.
    current_close = data["Close"].iloc[test_start:].to_numpy()

    # Evaluate LSTM.
    mae, rmse, directional_accuracy = evaluate_predictions(
        y_test,
        predictions,
        current_close,
    )

    # Naive benchmark: tomorrow's close equals today's close.
    naive_predictions = current_close

    naive_mae, naive_rmse, naive_direction = evaluate_predictions(
        y_test,
        naive_predictions,
        current_close,
    )

    # Display results.
    logger.info("=" * 50)
    logger.info(f"LSTM RESULTS FOR {ticker}")
    logger.info("=" * 50)

    logger.info(f"MAE: {mae:.4f}")
    logger.info(f"RMSE: {rmse:.4f}")
    logger.info(
        f"Directional Accuracy: {directional_accuracy:.2f}%"
    )

    logger.info("-" * 50)
    logger.info("NAIVE BENCHMARK")

    logger.info(f"Naive MAE: {naive_mae:.4f}")
    logger.info(f"Naive RMSE: {naive_rmse:.4f}")
    logger.info(
        f"Naive Directional Accuracy: {naive_direction:.2f}%"
    )

    # Save model weights.
    torch.save(
        model.state_dict(),
        MODEL_DIR / f"{ticker}_lstm.pth",
    )

    # Save both scalers.
    joblib.dump(
        feature_scaler,
        MODEL_DIR / f"{ticker}_lstm_scaler.joblib",
    )

    joblib.dump(
        target_scaler,
        MODEL_DIR / f"{ticker}_lstm_target_scaler.joblib",
    )

    # Save training history.
    history.to_csv(
        MODEL_DIR / f"{ticker}_lstm_history.csv",
        index=False,
    )

    # Save test predictions.
    prediction_results = pd.DataFrame({
        "Date": data.index[test_start:],
        "Actual_Next_Day_Close": y_test,
        "LSTM_Predicted_Close": predictions,
        "Naive_Predicted_Close": naive_predictions,
    })

    prediction_results.to_csv(
        DATA_DIR / f"{ticker}_lstm_predictions.csv",
        index=False,
    )

    logger.info("Model, scalers, history and predictions saved.")
    logger.info("LSTM training completed successfully.")


if __name__ == "__main__":
    main()
