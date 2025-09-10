import requests
import pandas as pd
import time
from datetime import datetime, timedelta

BINANCE_URL = "https://api.binance.com/api/v3/klines"

def fetch_binance_ohlcv(symbol, start_date, end_date, interval, filename):
    print(f"Fetching {symbol} data from {start_date} to {end_date}...")
    start_ts = int(datetime.strptime(start_date, "%Y-%m-%d").timestamp() * 1000)
    end_ts = int(datetime.strptime(end_date, "%Y-%m-%d").timestamp() * 1000)
    all_data = []
    limit = 1000  # Binance max limit per request

    while start_ts < end_ts:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": start_ts,
            "endTime": min(start_ts + limit * 60 * 60 * 1000, end_ts),
            "limit": limit
        }
        response = requests.get(BINANCE_URL, params=params)
        data = response.json()
        if not data:
            break
        all_data.extend(data)
        # Move to next batch
        start_ts = data[-1][0] + 60 * 60 * 1000  # next hour
        time.sleep(0.5)  # avoid rate limits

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
    start_date = "2019-01-01"
    end_date = "2025-08-31"
    fetch_binance_ohlcv("DOGEUSDT", start_date, end_date, "1h", "doge_binance_hourly.csv")
    fetch_binance_ohlcv("BTCUSDT", start_date, end_date, "1h", "btc_binance_hourly.csv")

if __name__ == "__main__":
    main()