import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import correlate
from scipy.stats import zscore
import os
import requests

# --- FRED API fetch utility (from m2.py) ---
def fetch_fred_data(series_id, api_key, start_date='2015-01-01', end_date='2025-08-31'):
    url = "https://api.stlouisfed.org/fred/series/observations"
    params = {
        'series_id': series_id,
        'api_key': api_key,
        'file_type': 'json',
        'observation_start': start_date,
        'observation_end': end_date
    }
    response = requests.get(url, params=params)
    response.raise_for_status()
    data = response.json()
    if 'observations' not in data:
        raise ValueError(f'No data for {series_id}')
    df = pd.DataFrame(data['observations'])
    df['date'] = pd.to_datetime(df['date'])
    df['value'] = pd.to_numeric(df['value'], errors='coerce')
    df = df.dropna(subset=['value'])
    df = df.set_index('date')
    return df[['value']]

# --- Download and save all required datasets ---
def fetch_and_save_all(api_key, outdir):
    os.makedirs(outdir, exist_ok=True)
    # Main liquidity series
    series = {
        'US_M2': 'M2SL',
        'Fed_Assets': 'WALCL',
        'EU_M3': 'MABMM301EZM189S',
    }
    # Download and save each
    liq_df = pd.DataFrame()
    for name, sid in series.items():
        df = fetch_fred_data(sid, api_key)
        df = df.rename(columns={'value': name})
        liq_df = liq_df.join(df, how='outer') if not liq_df.empty else df
        df.to_csv(os.path.join(outdir, f'{name}.csv'))
    # Global Liquidity Index
    liq_df['Global_Liquidity_Index'] = liq_df.mean(axis=1)
    liq_df = liq_df.resample('M').last()
    liq_df.to_csv(os.path.join(outdir, 'm2_liquidity.csv'))
    print('✅ Downloaded and saved all liquidity datasets.')

from dotenv import load_dotenv
# --- Use these in load_merged_data if files missing ---
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(__file__)), '.env'))
FRED_API_KEY = os.getenv('FRED_API_KEY', 'YOUR_API_KEY_HERE')
# --- Load merged data from previous analysis ---
def load_merged_data():
    root = os.path.dirname(os.path.dirname(__file__))
    m2_csv = os.path.join(root, 'datasets', 'm2_merged.csv')
    liq_csv = os.path.join(root, 'datasets', 'm2_liquidity.csv')
    btc_csv = os.path.join(root, 'datasets', 'btc_yf.csv')
    # If none exist, fetch and save
    if not (os.path.exists(m2_csv) or (os.path.exists(liq_csv) and os.path.exists(btc_csv))):
        fetch_and_save_all(FRED_API_KEY, os.path.join(root, 'datasets'))
    # Try to load as before
    if os.path.exists(m2_csv):
        df = pd.read_csv(m2_csv, parse_dates=['Date'], index_col='Date')
        return df
    if os.path.exists(liq_csv) and os.path.exists(btc_csv):
        liq = pd.read_csv(liq_csv, parse_dates=['date'])
        btc = pd.read_csv(btc_csv, parse_dates=['Date'])
        if 'Global_Liquidity_Index' not in liq.columns:
            raise ValueError('m2_liquidity.csv must have a Global_Liquidity_Index column.')
        if 'Close' not in btc.columns:
            raise ValueError('btc_yf.csv must have a Close column.')
        liq = liq.rename(columns={'date': 'Date'})
        liq = liq[['Date', 'Global_Liquidity_Index']].dropna()
        btc = btc[['Date', 'Close']].rename(columns={'Close': 'BTC_Price'}).dropna()
        merged = pd.merge(liq, btc, on='Date', how='inner')
        merged = merged.set_index('Date')
        merged = merged.resample('ME').last().dropna()
        return merged
    raise FileNotFoundError('Could not fetch or reconstruct required datasets!')

# --- Cross-correlation function (CCF) analysis ---
def cross_correlation_analysis(df, max_lag=12):
    # Ensure numeric types
    x = pd.to_numeric(df['Global_Liquidity_Index'], errors='coerce').values
    y = pd.to_numeric(df['BTC_Price'], errors='coerce').values
    # Standardize (z-score)
    x = zscore(x, nan_policy='omit')
    y = zscore(y, nan_policy='omit')
    # Remove NaNs
    mask = ~np.isnan(x) & ~np.isnan(y)
    x = x[mask]
    y = y[mask]
    # Compute cross-correlation
    lags = np.arange(-max_lag, max_lag+1)
    ccf = [np.corrcoef(x[max(0,lag):len(x)-max(0,-lag)], y[max(0,-lag):len(y)-max(0,lag)])[0,1] for lag in lags]
    return lags, ccf

# --- Main script ---
def main():
    print('🔎 CCF Analysis: Global Liquidity vs BTC Price')
    df = load_merged_data()
    lags, ccf = cross_correlation_analysis(df, max_lag=12)
    # Plot
    plt.figure(figsize=(10,6))
    plt.stem(lags, ccf, basefmt=" ", linefmt='b-', markerfmt='bo')
    plt.xlabel('Lag (months)')
    plt.ylabel('Correlation')  # Changed label
    plt.title('Cross-correlation Function (CCF): Global Liquidity vs BTC Price')
    plt.axhline(0, color='gray', linestyle='--', linewidth=1)
    plt.axvline(0, color='red', linestyle='--', linewidth=1)
    plt.tight_layout()
    plt.savefig('m2_ccf.png', dpi=200)
    plt.show()
    # Print max correlation and lag
    max_idx = np.argmax(np.abs(ccf))
    print(f'Max absolute correlation: {ccf[max_idx]:.3f} at lag {lags[max_idx]} months')

if __name__ == '__main__':
    main()

# Confirm lag units:
# The resample('ME') in load_merged_data() makes the data monthly, so lags are in months.
