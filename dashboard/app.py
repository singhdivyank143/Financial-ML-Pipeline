
from pathlib import Path

import pandas as pd
import streamlit as st


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "processed"

BENCHMARK_FILE = DATA_DIR / "benchmark_results.csv"


# ==========================================================
# 2. STREAMLIT PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Financial ML Research Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================================
# 3. CUSTOM CSS
# ==========================================================

st.markdown(
    """
    <style>
    .main {
        background-color: #0e1117;
    }

    .block-container {
        padding-top: 2rem;
    }

    h1, h2, h3 {
        color: #e6edf3;
    }

    div[data-testid="stMetric"] {
        background-color: #161b22;
        border: 1px solid #30363d;
        padding: 15px;
        border-radius: 10px;
    }

    div[data-testid="stMetricValue"] {
        color: #58a6ff;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==========================================================
# 4. DATA LOADING
# ==========================================================

@st.cache_data
def load_benchmark_results():

    if not BENCHMARK_FILE.exists():
        return None

    return pd.read_csv(BENCHMARK_FILE)


@st.cache_data
def load_prediction_file(filename):

    file_path = DATA_DIR / filename

    if not file_path.exists():
        return None

    return pd.read_csv(file_path)


# ==========================================================
# 5. LOAD BENCHMARK DATA
# ==========================================================

benchmark_df = load_benchmark_results()


# ==========================================================
# 6. SIDEBAR
# ==========================================================

st.sidebar.title("Financial ML Dashboard")

st.sidebar.markdown("---")

st.sidebar.subheader("Project Information")

st.sidebar.write(
    "**Project:** Scalable Financial Time-Series "
    "Prediction and Experiment Tracking"
)

st.sidebar.write("**Framework:** PyTorch")

st.sidebar.write("**Experiment Tracking:** MLflow")

st.sidebar.write("**Hardware:** NVIDIA RTX 3050")

st.sidebar.markdown("---")

ticker = st.sidebar.selectbox(
    "Select Stock Ticker",
    ["AAPL", "MSFT"]
)

analysis_type = st.sidebar.selectbox(
    "Select Analysis",
    [
        "Price Prediction",
        "Return Prediction"
    ]
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Academic research project | Financial Machine Learning"
)


# ==========================================================
# 7. MAIN HEADER
# ==========================================================

st.title("📈 Financial Time-Series Research Dashboard")

st.markdown(
    """
    An interactive dashboard for evaluating machine learning
    models for financial time-series prediction.

    Compare traditional machine learning, deep learning,
    naive forecasting baselines, and experiment results.
    """
)

st.markdown("---")


# ==========================================================
# 8. VALIDATE BENCHMARK DATA
# ==========================================================

if benchmark_df is None:

    st.error(
        "Benchmark results not found. "
        "Run python src/benchmark_models.py first."
    )

    st.stop()


# ==========================================================
# 9. FILTER BENCHMARK RESULTS
# ==========================================================

selected_task = (
    "Next-day price prediction"
    if analysis_type == "Price Prediction"
    else "Next-day return prediction"
)

ticker_results = benchmark_df[
    (benchmark_df["Ticker"] == ticker)
    & (benchmark_df["Task"] == selected_task)
].copy()


if ticker_results.empty:

    st.warning(
        "No benchmark results available for this selection."
    )

    st.stop()


# ==========================================================
# 10. PERFORMANCE METRICS
# ==========================================================

st.subheader(f"{ticker} Model Performance")

best_mae_row = ticker_results.loc[
    ticker_results["MAE"].idxmin()
]

best_rmse_row = ticker_results.loc[
    ticker_results["RMSE"].idxmin()
]

best_direction_row = ticker_results.loc[
    ticker_results["Directional_Accuracy_Percent"].idxmax()
]

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Lowest MAE",
        f"{best_mae_row['MAE']:.5f}",
        help=f"Model: {best_mae_row['Model']}"
    )

with col2:

    st.metric(
        "Lowest RMSE",
        f"{best_rmse_row['RMSE']:.5f}",
        help=f"Model: {best_rmse_row['Model']}"
    )

with col3:

    st.metric(
        "Highest Directional Accuracy",
        f"{best_direction_row['Directional_Accuracy_Percent']:.2f}%",
        help=f"Model: {best_direction_row['Model']}"
    )


st.markdown("---")


# ==========================================================
# 11. MODEL COMPARISON TABLE
# ==========================================================

st.subheader("Model Benchmark Comparison")

display_columns = [
    "Model",
    "MAE",
    "RMSE",
    "Directional_Accuracy_Percent",
    "Naive_MAE",
    "Naive_RMSE",
    "MAE_Improvement_Percent"
]

comparison_df = ticker_results[display_columns].copy()

comparison_df = comparison_df.rename(
    columns={
        "Directional_Accuracy_Percent": "Direction Accuracy (%)",
        "Naive_MAE": "Naive MAE",
        "Naive_RMSE": "Naive RMSE",
        "MAE_Improvement_Percent": "MAE Improvement (%)"
    }
)

st.dataframe(
    comparison_df,
    width="stretch",
    hide_index=True
)


# ==========================================================
# 12. ERROR COMPARISON CHART
# ==========================================================

st.subheader("Model Error Comparison")

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Mean Absolute Error (MAE)**")

    mae_chart = ticker_results.set_index("Model")[["MAE"]]

    st.bar_chart(mae_chart, width="stretch")

with col2:
    st.markdown("**Root Mean Squared Error (RMSE)**")

    rmse_chart = ticker_results.set_index("Model")[["RMSE"]]

    st.bar_chart(rmse_chart, width="stretch")



# ==========================================================
# 13. MODEL IMPROVEMENT ANALYSIS
# ==========================================================

st.subheader("Performance Against Naive Baseline")

for _, row in ticker_results.iterrows():

    improvement = row["MAE_Improvement_Percent"]

    if improvement > 0:

        st.success(
            f"{row['Model']}: {improvement:.2f}% "
            "MAE improvement over the naive baseline."
        )

    else:

        st.warning(
            f"{row['Model']}: {abs(improvement):.2f}% "
            "higher MAE than the naive baseline."
        )


st.markdown("---")


# ==========================================================
# 14. PRICE PREDICTION VISUALIZATION
# ==========================================================

if analysis_type == "Price Prediction":

    st.subheader("Actual vs Predicted Stock Prices")

    model_options = [
        "Linear Regression",
        "MLP",
        "LSTM",
        "LSTM Returns"
    ]

    selected_model = st.selectbox(
        "Choose a model to visualize",
        model_options
    )

    prediction_files = {
        "Linear Regression": (
            f"{ticker}_baseline_predictions.csv"
        ),
        "MLP": (
            f"{ticker}_mlp_predictions.csv"
        ),
        "LSTM": (
            f"{ticker}_lstm_predictions.csv"
        ),
        "LSTM Returns": (
            f"{ticker}_lstm_returns_predictions.csv"
        )
    }

    prediction_df = load_prediction_file(
        prediction_files[selected_model]
    )

    if prediction_df is None:

        st.error("Prediction file not found.")

    else:

        chart_df = pd.DataFrame()

        chart_df["Date"] = pd.to_datetime(
            prediction_df["Date"]
        )

        chart_df["Actual Price"] = pd.to_numeric(
            prediction_df["Actual_Next_Day_Close"]
        )

        if selected_model == "LSTM":

            chart_df["Predicted Price"] = pd.to_numeric(
                prediction_df["LSTM_Predicted_Close"]
            )

            chart_df["Naive Prediction"] = pd.to_numeric(
                prediction_df["Naive_Predicted_Close"]
            )

        elif selected_model == "LSTM Returns":

            chart_df["Predicted Price"] = pd.to_numeric(
                prediction_df["Predicted_Next_Day_Close"]
            )

            chart_df["Naive Prediction"] = pd.to_numeric(
                prediction_df["Current_Close"]
            )

        else:

            chart_df["Predicted Price"] = pd.to_numeric(
                prediction_df["Predicted_Next_Day_Close"]
            )

            chart_df["Naive Prediction"] = pd.to_numeric(
                prediction_df["Naive_Prediction"]
            )

        chart_df = chart_df.set_index("Date")

        st.line_chart(
            chart_df,
            width="stretch"
        )

        st.caption(
            "The chart compares actual closing prices, "
            "model predictions, and the naive forecast."
        )

        st.write("Prediction Data Preview")

        st.dataframe(
            chart_df.head(20),
            width="stretch"
        )


# ==========================================================
# 15. RETURN PREDICTION VISUALIZATION
# ==========================================================

else:

    st.subheader("Actual vs Predicted Daily Returns")

    return_df = load_prediction_file(
        f"{ticker}_lstm_returns_predictions.csv"
    )

    if return_df is None:

        st.error("Return prediction file not found.")

    else:

        return_chart = pd.DataFrame()

        return_chart["Date"] = pd.to_datetime(
            return_df["Date"]
        )

        return_chart["Actual Return"] = pd.to_numeric(
            return_df["Actual_Return"]
        )

        return_chart["Predicted Return"] = pd.to_numeric(
            return_df["Predicted_Return"]
        )

        return_chart["Zero Return Baseline"] = 0.0

        return_chart = return_chart.set_index("Date")

        st.line_chart(
            return_chart,
            width="stretch"
        )

        st.caption(
            "Returns are represented as decimal values. "
            "For example, 0.01 represents a 1% return."
        )

        st.write("Return Prediction Preview")

        st.dataframe(
            return_chart.head(20),
            width="stretch"
        )


# ==========================================================
# 16. MLflow INFORMATION
# ==========================================================

st.markdown("---")

st.subheader("Experiment Tracking")

st.write(
    """
    Model parameters, metrics, and experiment artifacts
    are tracked using MLflow.
    """
)

st.markdown(
    "[Open MLflow Experiment Tracking](http://127.0.0.1:5000)"
)

st.info(
    "Start your MLflow tracking server separately "
    "to access the experiment interface."
)


# ==========================================================
# 17. PROJECT FOOTER
# ==========================================================

st.markdown("---")

st.caption(
    "Scalable Financial Time-Series Prediction and "
    "Experiment Tracking | Research Dashboard"
)

st.caption(
    "Results are based on historical test-set predictions. "
    "They do not represent guaranteed future investment performance."
)
