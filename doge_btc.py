#Yfinance epic worked

import yfinance as yf
import pandas as pd

def fetch_yf_data(ticker, start, end, filename):
    print(f"Fetching {ticker} data from {start} to {end}...")
    df = yf.download(ticker, start=start, end=end, interval="1d")
    df.reset_index(inplace=True)
    df = df[["Date", "Open", "High", "Low", "Close", "Volume"]]
    df.to_csv(filename, index=False)
    print(f"Saved {filename} ({len(df)} rows)")

def main():
    start_date = "2019-01-01"
    end_date = "2025-09-01"
    fetch_yf_data("DOGE-USD", start_date, end_date, "doge_yf.csv")
    fetch_yf_data("BTC-USD", start_date, end_date, "btc_yf.csv")

if __name__ == "__main__":
    main()