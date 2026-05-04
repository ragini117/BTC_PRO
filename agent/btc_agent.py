import os
from tools import predict_tool, live_price_tool


def run_agent(seq_len: int = 50):
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    model_path = os.path.join(base_dir, "models", "btc_lstm_model.h5")
    scaler_path = os.path.join(base_dir, "models", "scaler.pkl")

    closes = live_price_tool.fetch_recent_closes(limit=200)

    predicted = predict_tool.predict_next_from_closes(
        model_path,
        scaler_path,
        closes,
        seq_len=seq_len
    )

    live = live_price_tool.get_live_price()

    diff = predicted - live
    pct = (diff / live) * 100

    return {
        "predicted": float(predicted),
        "live": float(live),
        "diff": float(diff),
        "pct_diff": float(pct),
    }


if __name__ == "__main__":
    print(run_agent())