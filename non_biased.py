import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy import stats
from statsmodels.tsa.stattools import grangercausalitytests, adfuller
import warnings
warnings.filterwarnings('ignore')

class UnbiasedCryptoAnalyzer:
    def __init__(self):
        self.load_all_data()
        self.define_periods()
        self.prepare_features()
    
    def load_all_data(self):
        """Load both hourly and daily data"""
        print("Loading data...")
        
        # Hourly data
        self.btc_hourly = pd.read_csv('btc_binance_hourly.csv', parse_dates=['Date'])
        self.doge_hourly = pd.read_csv('doge_binance_hourly.csv', parse_dates=['Date'])
        
        # Daily data  
        self.btc_daily = pd.read_csv('btc_yf.csv', parse_dates=['Date'])
        self.doge_daily = pd.read_csv('doge_yf.csv', parse_dates=['Date'])
        
        # Clean and merge
        self.prepare_datasets()
        
    def prepare_datasets(self):
        """Prepare and merge datasets"""
        
        # Hourly data preparation
        btc_h = self.btc_hourly[['Date', 'Close', 'Volume']].rename(columns={
            'Close': 'BTC_Close', 'Volume': 'BTC_Volume'
        })
        doge_h = self.doge_hourly[['Date', 'Close', 'Volume']].rename(columns={
            'Close': 'DOGE_Close', 'Volume': 'DOGE_Volume'  
        })
        
        self.hourly_df = pd.merge(btc_h, doge_h, on='Date', how='inner').sort_values('Date')
        self.hourly_df = self.hourly_df.dropna()
        
        # Daily data preparation
        btc_d = self.btc_daily[['Date', 'Close', 'Volume']].rename(columns={
            'Close': 'BTC_Close', 'Volume': 'BTC_Volume'
        })
        doge_d = self.doge_daily[['Date', 'Close', 'Volume']].rename(columns={
            'Close': 'DOGE_Close', 'Volume': 'DOGE_Volume'
        })
        
        self.daily_df = pd.merge(btc_d, doge_d, on='Date', how='inner').sort_values('Date')
        self.daily_df = self.daily_df.dropna()
        
        print(f"Hourly data: {len(self.hourly_df)} observations")
        print(f"Daily data: {len(self.daily_df)} observations")
    
    def define_periods(self):
        """Define the 4 market periods"""
        self.periods = {
            'Pre-meme (2019-2020)': ('2019-01-01', '2020-12-31'),
            'Meme Season (2021)': ('2021-01-01', '2021-12-31'),
            'Crypto Winter (2022-2023)': ('2022-01-01', '2023-12-31'),
            'ETF Era (2024-2025)': ('2024-01-01', '2025-12-31')
        }
        
    def prepare_features(self):
        """Create market-based features (no events)"""
        for df_name, df in [('hourly', self.hourly_df), ('daily', self.daily_df)]:
            # Ensure numeric types for all relevant columns
            df['BTC_Close'] = pd.to_numeric(df['BTC_Close'], errors='coerce')
            df['DOGE_Close'] = pd.to_numeric(df['DOGE_Close'], errors='coerce')
            df['BTC_Volume'] = pd.to_numeric(df['BTC_Volume'], errors='coerce')
            df['DOGE_Volume'] = pd.to_numeric(df['DOGE_Volume'], errors='coerce')
            df = df.dropna()

            # Returns
            df['BTC_ret'] = df['BTC_Close'].pct_change()
            df['DOGE_ret'] = df['DOGE_Close'].pct_change()

            # Volatility (different windows for hourly vs daily)
            if df_name == 'hourly':
                vol_window = 24  # 24 hours = 1 day
                momentum_window = 168  # 7 days
            else:
                vol_window = 30  # 30 days
                momentum_window = 30  # 30 days

            df['BTC_vol'] = df['BTC_ret'].rolling(vol_window).std()
            df['DOGE_vol'] = df['DOGE_ret'].rolling(vol_window).std()

            # Momentum 
            df['BTC_momentum'] = df['BTC_Close'].pct_change(momentum_window)
            df['DOGE_momentum'] = df['DOGE_Close'].pct_change(momentum_window)

            # Relative metrics
            df['DOGE_BTC_ratio'] = df['DOGE_Close'] / df['BTC_Close']
            df['Volume_ratio'] = df['DOGE_Volume'] / df['BTC_Volume']

            # Rolling correlations (market-based)
            df['Rolling_corr'] = df['BTC_ret'].rolling(vol_window).corr(df['DOGE_ret'])

            # Volume surge indicators
            df['BTC_vol_surge'] = (df['BTC_Volume'] / df['BTC_Volume'].rolling(vol_window).mean()) - 1
            df['DOGE_vol_surge'] = (df['DOGE_Volume'] / df['DOGE_Volume'].rolling(vol_window).mean()) - 1

            # Clean data
            df.dropna(inplace=True)
            # Update the dataframe in the class
            if df_name == 'hourly':
                self.hourly_df = df
            else:
                self.daily_df = df

if __name__ == "__main__":
    analyzer = UnbiasedCryptoAnalyzer()
    print("\nHourly Data Sample:")
    print(analyzer.hourly_df.head())
    print("\nDaily Data Sample:")
    print(analyzer.daily_df.head())
    # Example plot: rolling correlation (hourly)
    plt.figure(figsize=(12,4))
    plt.plot(analyzer.hourly_df['Date'], analyzer.hourly_df['Rolling_corr'])
    plt.title('Hourly Rolling Correlation (BTC vs DOGE)')
    plt.xlabel('Date')
    plt.ylabel('Correlation')
    plt.tight_layout()
    plt.savefig('hourly_rolling_correlation.png', dpi=200)
    plt.show()