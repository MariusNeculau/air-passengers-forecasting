# ✈️ Air Passengers Forecasting

Time series forecasting project comparing **SARIMA** (statistical) vs **LSTM** (deep learning) models for predicting airline passenger numbers.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-green.svg)

## 📊 Project Overview

This project implements and compares two forecasting approaches on the classic **AirPassengers dataset** (1949-1960):

| Model | Type | Description |
|-------|------|-------------|
| **SARIMA** | Statistical | Seasonal ARIMA with parameters (1,1,1)(1,1,1,12) |
| **LSTM** | Deep Learning | 3-layer LSTM with dropout regularization |

## 🎯 Results

| Metric | SARIMA | LSTM |
|--------|--------|------|
| MAE | ~15 | ~20 |
| RMSE | ~20 | ~25 |
| MAPE | ~3.5% | ~4.5% |

> **Winner: SARIMA** - Better performance on this dataset with strong seasonal patterns.

## 📁 Project Structure

```
air-passengers-forecasting/
├── data/
│   └── AirPassengers.csv
├── outputs/
│   ├── sarima_predictions.png
│   ├── lstm_predictions.png
│   └── comparison.png
├── air_passengers_forecasting.py
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/MariusNeculau/air-passengers-forecasting.git
cd air-passengers-forecasting
pip install -r requirements.txt
```

### 2. Run

```bash
python air_passengers_forecasting.py
```

### 3. View MLflow Dashboard (optional)

```bash
mlflow ui
# Open http://localhost:5000
```

## 🔧 Technologies

- **Data Processing:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Statistical Model:** Statsmodels (SARIMAX)
- **Deep Learning:** TensorFlow/Keras (LSTM)
- **Experiment Tracking:** MLflow
- **Preprocessing:** Scikit-learn (MinMaxScaler)

## 📈 Methodology

1. **Exploratory Analysis**
   - Time series visualization
   - Seasonal decomposition (trend, seasonality, residuals)
   - Stationarity test (ADF)

2. **SARIMA Model**
   - Parameters: (1,1,1) x (1,1,1,12)
   - Captures monthly seasonality
   - Trained on 80% of data

3. **LSTM Model**
   - Architecture: 3 LSTM layers (50 units each) + Dropout(0.2)
   - Look-back window: 12 months
   - Early stopping with patience=10

4. **Comparison**
   - Metrics: MAE, RMSE, MAPE
   - Ensemble prediction (average of both models)

## 📊 Visualizations

### SARIMA Predictions
![SARIMA Predictions](outputs/sarima_grup2.png)

### LSTM Predictions
![LSTM Predictions](outputs/lstm_pred_grup2.png)

### LSTM Training Loss
![LSTM Training](outputs/lstm_train_grup2.png)

### Model Comparison
![Comparison](outputs/comparison_grup2.png)

## 🎓 Learning Outcomes

- Time series preprocessing and analysis
- Statistical forecasting (SARIMA)
- Deep learning for sequences (LSTM)
- Experiment tracking with MLflow
- Model comparison and evaluation

## 📝 License

MIT License - feel free to use this project for learning and portfolio purposes.

## 👤 Author

**Marius Neculau**
- GitHub: [@MariusNeculau](https://github.com/MariusNeculau)
