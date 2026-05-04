import os
import requests
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


# Using Binance API to fetch 15 min candle . we will use close price for prediction

BINANCE_KLINES = "https://api.binance.com/api/v3/klines"


def fetch_klines(symbol="BTCUSDT", interval="15m", limit=1000):
    params = {
        "symbol": symbol,
        "interval": interval,
        "limit": limit
    }

    response = requests.get(BINANCE_KLINES, params=params, timeout=10)
    response.raise_for_status()

    data = response.json()

    df = pd.DataFrame(data, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_asset_volume", "number_of_trades",
        "taker_buy_base", "taker_buy_quote", "ignore"
    ])

    df["close"] = df["close"].astype(float)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")

    return df


def create_sequences(data, seq_len=50):
    X, y = [], []

    for i in range(len(data) - seq_len):
        X.append(data[i:i + seq_len])
        y.append(data[i + seq_len])

    return np.array(X), np.array(y)


def build_model(seq_len):
    model = Sequential()

    model.add(LSTM(64, return_sequences=True, input_shape=(seq_len, 1)))
    model.add(Dropout(0.2))

    model.add(LSTM(32))
    model.add(Dropout(0.1))

    model.add(Dense(1))

    model.compile(optimizer="adam", loss="mse")

    return model


def main():
    print("Fetching 15-min BTC data from Binance...")
    df = fetch_klines(limit=1000)

    closes = df["close"].values.reshape(-1, 1)

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(closes)

    SEQ_LEN = 50

    X, y = create_sequences(scaled.flatten(), SEQ_LEN)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    print("Data shape:", X.shape)

    model = build_model(SEQ_LEN)

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    print("Training the model...")

    history = model.fit(
        X,
        y,
        epochs=20,
        batch_size=64,
        validation_split=0.2,
        callbacks=[early_stop],
        verbose=1
    )

    # Visualization 1: Training Loss
    plt.figure(figsize=(10, 5))
    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("Model Loss During Training")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.show()

    # Visualization 2: Actual vs Predicted
    pred_scaled = model.predict(X, verbose=0)

    actual_prices = scaler.inverse_transform(y.reshape(-1, 1))
    predicted_prices = scaler.inverse_transform(pred_scaled)

    plt.figure(figsize=(12, 6))
    plt.plot(actual_prices, label="Actual BTC Close")
    plt.plot(predicted_prices, label="Predicted BTC Close")
    plt.title("Actual vs Predicted BTC Close Price")
    plt.xlabel("Time Steps")
    plt.ylabel("BTC Price (USDT)")
    plt.legend()
    plt.show()

    # Save model & scaler
    os.makedirs("models", exist_ok=True)

    model_path = "models/btc_lstm_model.h5"     #trained LSTM model
    scaler_path = "models/scaler.pkl"            #fitted scaler for preprocessing

    print("Saving model...")
    model.save(model_path)

    print("Saving scaler...")
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    print("Done! Files saved in models/")


if __name__ == "__main__":
    main()