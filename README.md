# btc-price-agent

Simple BTC 15-minute prediction agent using an LSTM and Binance API.

Structure:

- `data/` - place to store downloaded datasets
- `models/` - trained model and scaler saved here
- `tools/` - `predict_tool.py`, `live_price_tool.py`
- `agent/` - `btc_agent.py` orchestrates tools
- `train_model.py` - trains and saves the LSTM model
- `app.py` - Streamlit UI to run the agent
- `requirements.txt` - dependencies

Quick start

1. Create and activate a Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Train the model (creates `models/btc_lstm_model.h5` and `models/scaler.pkl`):

```bash
python train_model.py
```

4. Run the Streamlit app:

```bash
streamlit run app.py
```

Notes:
- The code uses Binance public REST endpoints for historical 15m candles and live price.
