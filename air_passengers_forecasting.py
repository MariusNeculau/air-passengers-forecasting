"""
Air Passengers Forecasting - SARIMA vs LSTM Comparison
=======================================================
Time series forecasting comparing statistical (SARIMA) and 
deep learning (LSTM) approaches on the classic AirPassengers dataset.

Author: Marius Neculau
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

import mlflow
import mlflow.keras
import mlflow.statsmodels

import os

# Configuration
plt.style.use('seaborn-v0_8-darkgrid')
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# Paths
DATA_PATH = 'data/AirPassengers.csv'
OUTPUT_PATH = 'outputs/'
os.makedirs(OUTPUT_PATH, exist_ok=True)


def load_and_explore_data(filepath: str) -> pd.DataFrame:
    """Load and prepare time series data."""
    df = pd.read_csv(filepath)
    df['Month'] = pd.to_datetime(df['Month'])
    df = df.set_index('Month').sort_index()
    
    print(f"✅ Loaded {len(df)} observations")
    print(f"📅 Period: {df.index[0].strftime('%Y-%m')} to {df.index[-1].strftime('%Y-%m')}")
    print(f"\n{df.head()}")
    
    return df


def plot_time_series(df: pd.DataFrame, save_path: str = None):
    """Plot the time series data."""
    plt.figure(figsize=(14, 5))
    plt.plot(df.index, df['#Passengers'], linewidth=2.5, color='#2E86AB')
    plt.title('Monthly Airline Passengers (1949-1960)', fontsize=16, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Number of Passengers')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_decomposition(df: pd.DataFrame, save_path: str = None):
    """Decompose and plot time series components."""
    decomposition = seasonal_decompose(df['#Passengers'], model='multiplicative', period=12)
    
    fig, axes = plt.subplots(4, 1, figsize=(14, 10))
    
    components = [
        (decomposition.observed, 'Observed', '#2E86AB'),
        (decomposition.trend, 'Trend', '#A23B72'),
        (decomposition.seasonal, 'Seasonal', '#F18F01'),
        (decomposition.resid, 'Residual', '#C73E1D')
    ]
    
    for ax, (data, title, color) in zip(axes, components):
        data.plot(ax=ax, color=color, linewidth=1.5)
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel('')
    
    plt.suptitle('Time Series Decomposition', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def test_stationarity(series: pd.Series) -> dict:
    """Perform Augmented Dickey-Fuller test."""
    result = adfuller(series.dropna())
    
    print(f"\n🧪 Stationarity Test (ADF)")
    print(f"   Test Statistic: {result[0]:.4f}")
    print(f"   p-value: {result[1]:.4f}")
    print(f"   → {'Non-stationary (differencing needed)' if result[1] > 0.05 else 'Stationary'}")
    
    return {'statistic': result[0], 'p_value': result[1]}


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> dict:
    """Calculate and display forecasting metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    print(f"\n📊 {model_name} Metrics:")
    print(f"   MAE:  {mae:.2f}")
    print(f"   RMSE: {rmse:.2f}")
    print(f"   MAPE: {mape:.2f}%")
    
    return {'MAE': mae, 'RMSE': rmse, 'MAPE': mape}


def train_sarima(train_data: pd.DataFrame, test_data: pd.DataFrame, 
                 order: tuple = (1, 1, 1), 
                 seasonal_order: tuple = (1, 1, 1, 12)) -> tuple:
    """Train SARIMA model and generate predictions."""
    
    print(f"\n🚀 Training SARIMA{order}x{seasonal_order}...")
    
    model = SARIMAX(train_data['#Passengers'], order=order, seasonal_order=seasonal_order)
    result = model.fit(disp=False)
    
    predictions = result.forecast(steps=len(test_data))
    metrics = calculate_metrics(test_data['#Passengers'].values, predictions.values, "SARIMA")
    
    print("✅ SARIMA training complete!")
    
    return result, predictions, metrics


def train_lstm(df: pd.DataFrame, train_size: int, look_back: int = 12) -> tuple:
    """Train LSTM model and generate predictions."""
    
    print(f"\n🧠 Training LSTM (look_back={look_back})...")
    
    # Prepare data
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(df['#Passengers'].values.reshape(-1, 1))
    
    X, y = [], []
    for i in range(look_back, len(scaled_data)):
        X.append(scaled_data[i-look_back:i, 0])
        y.append(scaled_data[i, 0])
    
    X, y = np.array(X), np.array(y)
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))
    
    # Split
    train_size_lstm = int(len(X) * 0.8)
    X_train, X_test = X[:train_size_lstm], X[train_size_lstm:]
    y_train, y_test = y[:train_size_lstm], y[train_size_lstm:]
    
    # Build model
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(look_back, 1)),
        Dropout(0.2),
        LSTM(50, return_sequences=True),
        Dropout(0.2),
        LSTM(50),
        Dropout(0.2),
        Dense(1)
    ])
    
    model.compile(optimizer='adam', loss='mean_squared_error')
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=0)
    
    # Train
    history = model.fit(
        X_train, y_train,
        epochs=100,
        batch_size=16,
        validation_split=0.1,
        callbacks=[early_stop],
        verbose=1
    )
    
    # Predict
    predictions_scaled = model.predict(X_test, verbose=0)
    predictions = scaler.inverse_transform(predictions_scaled)
    y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))
    
    metrics = calculate_metrics(y_test_actual.flatten(), predictions.flatten(), "LSTM")
    
    print("✅ LSTM training complete!")
    
    return model, predictions.flatten(), y_test_actual.flatten(), metrics, history, scaler


def plot_predictions(train_data, test_data, predictions, model_name, metrics, save_path=None):
    """Plot model predictions vs actual values."""
    plt.figure(figsize=(14, 5))
    
    plt.plot(train_data.index, train_data['#Passengers'], 
             label='Training', linewidth=2, color='#2E86AB', alpha=0.7)
    plt.plot(test_data.index, test_data['#Passengers'], 
             label='Actual', linewidth=2.5, color='#C73E1D', marker='o', markersize=4)
    plt.plot(test_data.index, predictions, 
             label=f'{model_name} Prediction', linewidth=2.5, 
             color='#F18F01', linestyle='--', marker='s', markersize=4)
    
    plt.title(f'{model_name}: Predictions vs Actual', fontsize=16, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Number of Passengers')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    
    # Add metrics annotation
    textstr = f"RMSE: {metrics['RMSE']:.2f}\nMAPE: {metrics['MAPE']:.2f}%"
    plt.annotate(textstr, xy=(0.02, 0.98), xycoords='axes fraction',
                 fontsize=10, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_comparison(sarima_metrics: dict, lstm_metrics: dict, save_path: str = None):
    """Plot comparison of model metrics."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    
    metrics = ['MAE', 'RMSE', 'MAPE']
    colors = ['#2E86AB', '#9C4F96']
    
    for ax, metric in zip(axes, metrics):
        values = [sarima_metrics[metric], lstm_metrics[metric]]
        bars = ax.bar(['SARIMA', 'LSTM'], values, color=colors, alpha=0.8, edgecolor='black')
        ax.set_title(metric, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                   f'{val:.2f}', ha='center', va='bottom', fontweight='bold')
    
    plt.suptitle('Model Comparison: SARIMA vs LSTM', fontsize=16, fontweight='bold', y=1.05)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def main():
    """Main execution function."""
    print("=" * 70)
    print("✈️  AIR PASSENGERS FORECASTING - SARIMA vs LSTM")
    print("=" * 70)
    
    # Setup MLflow
    mlflow.set_experiment("Air_Passengers_Forecasting")
    
    # 1. Load and explore data
    print("\n📊 PART 1: DATA LOADING & EXPLORATION")
    print("-" * 70)
    
    df = load_and_explore_data(DATA_PATH)
    plot_time_series(df, f"{OUTPUT_PATH}time_series.png")
    plot_decomposition(df, f"{OUTPUT_PATH}decomposition.png")
    test_stationarity(df['#Passengers'])
    
    # 2. Split data
    train_size = int(len(df) * 0.8)
    train_data, test_data = df[:train_size], df[train_size:]
    print(f"\n📊 Split: Training={len(train_data)} | Test={len(test_data)}")
    
    # 3. Train SARIMA
    print("\n" + "=" * 70)
    print("📈 PART 2: SARIMA MODEL")
    print("=" * 70)
    
    with mlflow.start_run(run_name="SARIMA"):
        sarima_model, sarima_pred, sarima_metrics = train_sarima(train_data, test_data)
        
        mlflow.log_params({"model_type": "SARIMA", "order": "(1,1,1)", "seasonal_order": "(1,1,1,12)"})
        mlflow.log_metrics(sarima_metrics)
        
        plot_predictions(train_data, test_data, sarima_pred, "SARIMA", 
                        sarima_metrics, f"{OUTPUT_PATH}sarima_predictions.png")
    
    # 4. Train LSTM
    print("\n" + "=" * 70)
    print("🧠 PART 3: LSTM MODEL")
    print("=" * 70)
    
    with mlflow.start_run(run_name="LSTM"):
        lstm_model, lstm_pred, lstm_actual, lstm_metrics, lstm_history, scaler = train_lstm(df, train_size)
        
        mlflow.log_params({"model_type": "LSTM", "look_back": 12, "lstm_units": 50, "dropout": 0.2})
        mlflow.log_metrics(lstm_metrics)
        
        # Adjust test_data index for LSTM predictions
        test_idx = df.index[-len(lstm_pred):]
        test_data_lstm = df.loc[test_idx]
        
        plot_predictions(train_data, test_data_lstm, lstm_pred, "LSTM",
                        lstm_metrics, f"{OUTPUT_PATH}lstm_predictions.png")
    
    # 5. Comparison
    print("\n" + "=" * 70)
    print("⚖️  PART 4: MODEL COMPARISON")
    print("=" * 70)
    
    plot_comparison(sarima_metrics, lstm_metrics, f"{OUTPUT_PATH}comparison.png")
    
    # Determine winner
    winner = "SARIMA" if sarima_metrics['RMSE'] < lstm_metrics['RMSE'] else "LSTM"
    
    print(f"\n🏆 WINNER: {winner}")
    print(f"   SARIMA RMSE: {sarima_metrics['RMSE']:.2f}")
    print(f"   LSTM RMSE:   {lstm_metrics['RMSE']:.2f}")
    
    # 6. Future prediction
    print("\n" + "=" * 70)
    print("🔮 NEXT MONTH PREDICTION")
    print("=" * 70)
    
    sarima_final = SARIMAX(df['#Passengers'], order=(1,1,1), seasonal_order=(1,1,1,12)).fit(disp=False)
    sarima_next = sarima_final.forecast(steps=1).values[0]
    
    last_12 = scaler.transform(df['#Passengers'].values[-12:].reshape(-1, 1))
    X_next = np.reshape(last_12[:, 0], (1, 12, 1))
    lstm_next = scaler.inverse_transform(lstm_model.predict(X_next, verbose=0))[0][0]
    
    ensemble_pred = (sarima_next + lstm_next) / 2
    
    print(f"   SARIMA:   {sarima_next:.0f} passengers")
    print(f"   LSTM:     {lstm_next:.0f} passengers")
    print(f"   Ensemble: {ensemble_pred:.0f} passengers")
    
    print("\n" + "=" * 70)
    print("✅ FORECASTING COMPLETE!")
    print("=" * 70)
    print(f"\n📁 Outputs saved to: {OUTPUT_PATH}")
    print("📊 Run 'mlflow ui' to view experiment tracking")


if __name__ == "__main__":
    main()
