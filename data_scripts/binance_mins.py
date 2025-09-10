import requests
import pandas as pd
from datetime import datetime, timedelta
import time

BINANCE_URL = "https://api.binance.com/api/v3/klines"

# List of (symbol, date) pairs to fetch (replace with your actual dates)
# Example: [("BTCUSDT", "2021-05-19"), ("DOGEUSDT", "2021-05-19")]
SYMBOLS = ["BTCUSDT", "DOGEUSDT"]
DATES = [
    "2021-05-19",  # High Volatility, Major Event
    "2021-11-10",  # BTC ATH
    "2021-05-08",  # DOGE ATH
    "2022-06-13",  # Bear Market
    "2021-02-08",  # Bull Run
    # Add more dates as needed
]
INTERVAL = "5m"


def fetch_binance_ohlcv(symbol, date, interval, filename):
    start_dt = datetime.strptime(date, "%Y-%m-%d")
    end_dt = start_dt + timedelta(days=1)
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
            break
        all_data.extend(data)
        start_ts = data[-1][0] + 5 * 60 * 1000  # next 5m
        time.sleep(0.2)
    if not all_data:
        print(f"No data for {symbol} on {date}")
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
    for date in DATES:
        for symbol in SYMBOLS:
            fname = f"{symbol.lower()}_binance_5m_{date}.csv"
            print(f"Fetching {symbol} 5m data for {date}...")
            fetch_binance_ohlcv(symbol, date, INTERVAL, fname)

if __name__ == "__main__":
    main()
