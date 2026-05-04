import os
import pickle
import numpy as np
from tensorflow.keras.models import load_model


def predict_next_from_closes(model_path, scaler_path, closes, seq_len=50):
    """closes: iterable of recent close prices (floats)."""
    # Avoid deserializing training-only compile objects across TF/Keras versions.
    model = load_model(model_path, compile=False)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    arr = np.array(closes).reshape(-1, 1)
    scaled = scaler.transform(arr)
    if len(scaled) < seq_len:
        raise ValueError(f"Need at least {seq_len} closes to predict")
    window = scaled[-seq_len:]
    window = window.reshape((1, seq_len, 1))
    pred_scaled = model.predict(window, verbose=0)
    pred = scaler.inverse_transform(pred_scaled.reshape(-1, 1))[0, 0]
    return float(pred)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='models/btc_lstm_model.h5')
    parser.add_argument('--scaler', default='models/scaler.pkl')
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()
    if args.test:
        # quick smoke test placeholder
        print('Run predict_next_from_closes(...) with real closes from Binance or training data')
