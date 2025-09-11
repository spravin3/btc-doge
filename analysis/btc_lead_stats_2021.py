import pandas as pd
import numpy as np
from scipy.stats import pearsonr
import os

def load_all_minute_data(year=2021):
    dfs_btc = []
    dfs_doge = []
    for q in range(1, 5):
        btc_file = f'datasets/btcusdt_binance_5m_{year}_q{q}.csv'
        doge_file = f'datasets/dogeusdt_binance_5m_{year}_q{q}.csv'
        if os.path.exists(btc_file) and os.path.exists(doge_file):
            dfs_btc.append(pd.read_csv(btc_file, parse_dates=['Date']))
            dfs_doge.append(pd.read_csv(doge_file, parse_dates=['Date']))
    btc = pd.concat(dfs_btc, ignore_index=True)
    doge = pd.concat(dfs_doge, ignore_index=True)
    btc['Close'] = pd.to_numeric(btc['Close'], errors='coerce')
    doge['Close'] = pd.to_numeric(doge['Close'], errors='coerce')
    df = pd.merge(
        btc[['Date', 'Close']].rename(columns={'Close': 'BTC_Close'}),
        doge[['Date', 'Close']].rename(columns={'Close': 'DOGE_Close'}),
        on='Date', how='inner'
    ).dropna()
    df['BTC_ret'] = df['BTC_Close'].pct_change()
    df['DOGE_ret'] = df['DOGE_Close'].pct_change()
    df = df.dropna().reset_index(drop=True)
    return df

def cross_corr_lag(x, y, max_lag=12):
    lags = range(-max_lag, max_lag+1)
    corrs = []
    for lag in lags:
        if lag < 0:
            corr = pearsonr(x[:lag], y[-lag:])[0]
        elif lag > 0:
            corr = pearsonr(x[lag:], y[:-lag])[0]
        else:
            corr = pearsonr(x, y)[0]
        corrs.append(corr)
    peak_idx = np.argmax(np.abs(corrs))
    return lags[peak_idx], corrs[peak_idx]

def main():
    df = load_all_minute_data(2021)
    df['day'] = df['Date'].dt.date
    doge_lead_count = 0
    btc_lead_count = 0
    total_days = 0
    doge_lead_lags = []
    btc_lead_lags = []
    for day, day_df in df.groupby('day'):
        if len(day_df) < 24:
            continue
        lag, corr = cross_corr_lag(day_df['BTC_ret'].values, day_df['DOGE_ret'].values, max_lag=12)
        if lag > 0:
            doge_lead_count += 1
            doge_lead_lags.append(lag)
        elif lag < 0:
            btc_lead_count += 1
            btc_lead_lags.append(abs(lag))
        total_days += 1
    print(f"Total days analyzed: {total_days}")
    print(f"Days where DOGE led BTC: {doge_lead_count}")
    if doge_lead_count > 0:
        avg_lag = np.mean(doge_lead_lags)
        print(f"Average lead (DOGE over BTC): {avg_lag:.2f} x 5-min intervals = {avg_lag*5:.1f} minutes")
    else:
        print("No days found where DOGE led BTC.")
    print(f"\nDays where BTC led DOGE: {btc_lead_count}")
    if btc_lead_count > 0:
        avg_lag = np.mean(btc_lead_lags)
        print(f"Average lead (BTC over DOGE): {avg_lag:.2f} x 5-min intervals = {avg_lag*5:.1f} minutes")
    else:
        print("No days found where BTC led DOGE.")

if __name__ == "__main__":
    main()
