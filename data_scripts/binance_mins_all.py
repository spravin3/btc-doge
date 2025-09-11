import requests
import pandas as pd
from datetime import datetime, timedelta
import time
import os

BINANCE_URL = "https://api.binance.com/api/v3/klines"
SYMBOLS = ["BTCUSDT", "DOGEUSDT"]
INTERVAL = "5m"
START_DATE = "2021-01-01"
END_DATE = "2022-01-01"
CHUNK_DAYS = 90  # Split into ~3 months per file (quarterly)
DATASETS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'datasets')
os.makedirs(DATASETS_DIR, exist_ok=True)

def fetch_binance_ohlcv(symbol, start_dt, end_dt, interval, filename):
    start_ts = int(start_dt.timestamp() * 1000)
    end_ts = int(end_dt.timestamp() * 1000)
    all_data = []
    limit = 1000
    while start_ts < end_ts:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": start_ts,
            "endTime": min(start_ts + limit * 5 * 60 * 1000, end_ts),
            "limit": limit
        }
        response = requests.get(BINANCE_URL, params=params)
        data = response.json()
        if not data:
            # If no data, advance start_ts to end_ts to break loop
            start_ts = end_ts
            break
        all_data.extend(data)
        start_ts = data[-1][0] + 5 * 60 * 1000  # next 5m
        time.sleep(0.2)
    if not all_data:
        print(f"No data for {symbol} from {start_dt.date()} to {end_dt.date()}")
        return
    df = pd.DataFrame(all_data, columns=[
        "Open time", "Open", "High", "Low", "Close", "Volume",
        "Close time", "Quote asset volume", "Number of trades",
        "Taker buy base asset volume", "Taker buy quote asset volume", "Ignore"
    ])
    df["Date"] = pd.to_datetime(df["Open time"], unit="ms")
    df = df[["Date", "Open", "High", "Low", "Close", "Volume"]]
    df.to_csv(filename, index=False)
    print(f"Saved {filename} ({len(df)} rows)")

def main():
    for symbol in SYMBOLS:
        start_dt = datetime.strptime(START_DATE, "%Y-%m-%d")
        end_dt = datetime.strptime(END_DATE, "%Y-%m-%d")
        quarter = 1
        while start_dt < end_dt:
            chunk_end = min(start_dt + timedelta(days=CHUNK_DAYS), end_dt)
            fname = os.path.join(DATASETS_DIR, f"{symbol.lower()}_binance_5m_2021_q{quarter}.csv")
            print(f"Fetching {symbol} 5m data: {start_dt.date()} to {chunk_end.date()}...")
            fetch_binance_ohlcv(symbol, start_dt, chunk_end, INTERVAL, fname)
            start_dt = chunk_end
            quarter += 1

if __name__ == "__main__":
    main()
