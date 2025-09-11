import pandas as pd
import numpy as np
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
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
    peak_idx = np.argmax(corrs)
    return lags[peak_idx], corrs[peak_idx], lags, corrs

def main():
    df = load_all_minute_data(2021)
    df['day'] = df['Date'].dt.date
    doge_lead_days = []
    for day, day_df in df.groupby('day'):
        if len(day_df) < 24:
            continue
        lag, corr, lags, corrs = cross_corr_lag(day_df['BTC_ret'].values, day_df['DOGE_ret'].values, max_lag=12)
        # Only count if DOGE leads and correlation is positive
        if lag > 0 and corr > 0:
            doge_lead_days.append((day, lag, corr, lags, corrs, day_df))
    print(f"Days where DOGE led BTC: {len(doge_lead_days)}")
    for i, (day, lag, corr, lags, corrs, day_df) in enumerate(doge_lead_days, 1):
        print(f"DOGE led BTC on {day} (lag={lag} intervals, {lag*5} min, corr={corr:.3f})")
        plt.figure(figsize=(8,4))
        plt.plot(lags, corrs, marker='o')
        plt.title(f'Cross-correlation (BTC vs DOGE)\n{day} (DOGE leads by {lag*5} min)')
        plt.xlabel('Lag (5-min intervals, negative=BTC leads)')
        plt.ylabel('Correlation')
        plt.axvline(lag, color='red', linestyle='--', label=f'Peak lag: {lag}')
        plt.legend()
        plt.tight_layout()
        plt.savefig(f'doge_leads{i}.png', dpi=150)
        plt.close()
        if i >= 5:
            break

if __name__ == "__main__":
    main()
