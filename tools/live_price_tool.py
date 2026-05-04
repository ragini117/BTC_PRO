import requests
import time
from typing import List

BASE = "https://api.binance.com"


def get_live_price(symbol: str = "BTCUSDT") -> float:
    url = f"{BASE}/api/v3/ticker/price"
    r = requests.get(url, params={"symbol": symbol}, timeout=5)
    r.raise_for_status()
    data = r.json()
    return float(data["price"])


def fetch_recent_closes(symbol: str = "BTCUSDT", interval: str = "15m", limit: int = 200) -> List[float]:
    url = f"{BASE}/api/v3/klines"
    r = requests.get(url, params={"symbol": symbol, "interval": interval, "limit": limit}, timeout=10)
    r.raise_for_status()
    data = r.json()
    closes = [float(item[4]) for item in data]
    return closes


if __name__ == '__main__':
    print('Live price:', get_live_price())
