import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
import os

def load_minute_data(btc_file, doge_file):
    btc = pd.read_csv(btc_file, parse_dates=['Date'])
    doge = pd.read_csv(doge_file, parse_dates=['Date'])
    btc['Close'] = pd.to_numeric(btc['Close'], errors='coerce')
    doge['Close'] = pd.to_numeric(doge['Close'], errors='coerce')
    df = pd.merge(
        btc[['Date', 'Close']].rename(columns={'Close': 'BTC_Close'}),
        doge[['Date', 'Close']].rename(columns={'Close': 'DOGE_Close'}),
        on='Date', how='inner'
    ).dropna()
    df['BTC_ret'] = df['BTC_Close'].pct_change()
    df['DOGE_ret'] = df['DOGE_Close'].pct_change()
    df['BTC_vol'] = df['BTC_ret'].rolling(12).std()
    df['DOGE_vol'] = df['DOGE_ret'].rolling(12).std()
    df['combined_vol'] = df['BTC_vol'] + df['DOGE_vol']
    df = df.dropna().reset_index(drop=True)
    return df

def find_high_volatility_periods(df, quantile=0.8):
    threshold = df['combined_vol'].quantile(quantile)
    return df[df['combined_vol'] > threshold]

def find_ath_periods(df):
    btc_ath = df.loc[df['BTC_Close'] == df['BTC_Close'].max()]
    doge_ath = df.loc[df['DOGE_Close'] == df['DOGE_Close'].max()]
    return btc_ath, doge_ath

def find_major_events(df):
    return df[(abs(df['BTC_ret']) > 0.01) & (abs(df['DOGE_ret']) > 0.01)]

def find_bull_bear_runs(df):
    df['BTC_1h_ret'] = df['BTC_Close'].pct_change(12)
    df['DOGE_1h_ret'] = df['DOGE_Close'].pct_change(12)
    bull = df[(df['BTC_1h_ret'] > 0.01) & (df['DOGE_1h_ret'] > 0.01)]
    bear = df[(df['BTC_1h_ret'] < -0.01) & (df['DOGE_1h_ret'] < -0.01)]
    return bull, bear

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
    return lags[peak_idx], corrs[peak_idx], lags, corrs

def analyze_period(df, label, max_lag=12):
    if len(df) < max_lag * 2:
        print(f"{label}: Not enough data")
        return None
    x = df['BTC_ret'].values
    y = df['DOGE_ret'].values
    lag, corr, lags, corrs = cross_corr_lag(x, y, max_lag)
    print(f"{label}: Peak correlation {corr:.3f} at lag {lag} 5-min intervals")
    plt.figure(figsize=(8,4))
    plt.plot(lags, corrs, marker='o')
    plt.title(f'Cross-correlation (BTC vs DOGE) - {label}')
    plt.xlabel('Lag (5-min intervals, negative=BTC leads)')
    plt.ylabel('Correlation')
    plt.axvline(lag, color='red', linestyle='--', label=f'Peak lag: {lag}')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'events_mins_{label.replace(" ", "_").lower()}.png', dpi=150)
    plt.close()
    return lag, corr

def main():
    # Find all 5m files in datasets
    files = os.listdir('datasets')
    btc_files = sorted([f for f in files if f.startswith('btcusdt_binance_5m_')])
    doge_files = sorted([f for f in files if f.startswith('dogeusdt_binance_5m_')])
    for btc_file, doge_file in zip(btc_files, doge_files):
        date = btc_file.split('_')[-1].replace('.csv','')
        print(f"\n==== {date} ====")
        df = load_minute_data(f'datasets/{btc_file}', f'datasets/{doge_file}')
        periods = {
            'High Volatility': find_high_volatility_periods(df),
            'BTC ATH': find_ath_periods(df)[0],
            'DOGE ATH': find_ath_periods(df)[1],
            'Major Events': find_major_events(df),
            'Bull Runs': find_bull_bear_runs(df)[0],
            'Bear Markets': find_bull_bear_runs(df)[1]
        }
        for label, period_df in periods.items():
            print(f"--- {label} ---")
            analyze_period(period_df, f"{label}_{date}")
    print("\nAnalysis complete. Check PNGs for each period and day.")

if __name__ == "__main__":
    main()
