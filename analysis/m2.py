import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import requests
import yfinance as yf
from datetime import datetime
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

import os
from dotenv import load_dotenv
# ============================================================================
# 🔑 FRED API KEY is now loaded from environment variable or .env file
# ============================================================================
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(__file__)), '.env'))
FRED_API_KEY = os.getenv('FRED_API_KEY', 'f36dfadb3af0881b26d36a671b733437')
# ============================================================================

class MinimalLiquidityAnalyzer:
    """Minimal but powerful crypto vs liquidity analysis"""
    
    def __init__(self):
        self.liquidity_data = None
        self.crypto_data = None
        self.merged_data = None
        # Load M2 series config from CSV
        import os
        m2_csv = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'datasets', 'm2_series.csv')
        m2_df = pd.read_csv(m2_csv)
        self.series_config = {row['description']: row['series_id'] for _, row in m2_df.iterrows()}
        # Exchange rates for USD conversion
        self.fx_rates = {
            'EURUSD': 'DEXUSEU',    # EUR/USD
            'JPYUSD': 'DEXJPUS',    # JPY/USD  
            'CNYUSD': 'DEXCHUS',    # CNY/USD
        }
        # Only BTC and DOGE for this analysis
        self.cryptos = ['BTC', 'DOGE']
        self.start_date = '2019-01-01'
        self.end_date = '2025-09-01'

    def fetch_fred_data(self, series_id, start_date='2015-01-01'):
        """Fetch data from FRED API"""
        print(f"📊 Fetching {series_id}...")
        
        url = "https://api.stlouisfed.org/fred/series/observations"
        params = {
            'series_id': series_id,
            'api_key': FRED_API_KEY,
            'file_type': 'json',
            'observation_start': start_date,
            'observation_end': '2025-08-31'
        }
        
        try:
            response = requests.get(url, params=params)
            response.raise_for_status()
            
            data = response.json()
            
            if 'observations' not in data:
                print(f"   ❌ No data returned for {series_id}")
                return None
                
            # Convert to DataFrame
            observations = data['observations']
            df = pd.DataFrame(observations)
            
            # Clean data
            df['date'] = pd.to_datetime(df['date'])
            df['value'] = pd.to_numeric(df['value'], errors='coerce')
            df = df.dropna(subset=['value'])
            df = df.set_index('date')
            
            print(f"   ✅ {len(df)} observations loaded")
            return df[['value']]
            
        except requests.RequestException as e:
            print(f"   ❌ API Error for {series_id}: {e}")
            return None
        except Exception as e:
            print(f"   ❌ Data Error for {series_id}: {e}")
            return None

    def load_liquidity_data(self):
        """Load and process all liquidity series"""
        print("\n🌍 LOADING GLOBAL LIQUIDITY DATA")
        print("=" * 40)
        
        # Check API key
        if FRED_API_KEY == "YOUR_API_KEY_HERE":
            print("❌ Please add your FRED API key at the top of the script!")
            print("   Get one free at: https://fred.stlouisfed.org/docs/api/api_key.html")
            return
        
        liquidity_series = {}
        
        # Load main liquidity series
        for name, fred_id in self.series_config.items():
            data = self.fetch_fred_data(fred_id)
            if data is not None:
                liquidity_series[name] = data['value']
        
        # Load exchange rates for conversion
        fx_data = {}
        for name, fred_id in self.fx_rates.items():
            data = self.fetch_fred_data(fred_id)
            if data is not None:
                fx_data[name] = data['value']
        
        if not liquidity_series:
            print("❌ No liquidity data loaded - check your API key")
            return
        
        # Create DataFrame
        self.liquidity_data = pd.DataFrame(liquidity_series)
        # Convert non-USD series to USD
        if 'EURUSD' in fx_data and 'EU_M3' in self.liquidity_data.columns:
            eur_rate = fx_data['EURUSD'].reindex(self.liquidity_data.index, method='ffill')
            self.liquidity_data['EU_M3'] = self.liquidity_data['EU_M3'] * eur_rate
            print("   🔄 Converted EUR to USD")
        if 'JPYUSD' in fx_data and 'JP_M2' in self.liquidity_data.columns:
            jpy_rate = fx_data['JPYUSD'].reindex(self.liquidity_data.index, method='ffill')
            self.liquidity_data['JP_M2'] = self.liquidity_data['JP_M2'] * jpy_rate
            print("   🔄 Converted JPY to USD")
        if 'CNYUSD' in fx_data and 'CN_M2' in self.liquidity_data.columns:
            cny_rate = fx_data['CNYUSD'].reindex(self.liquidity_data.index, method='ffill')
            self.liquidity_data['CN_M2'] = self.liquidity_data['CN_M2'] * cny_rate
            print("   🔄 Converted CNY to USD")
        # Create Global Liquidity Index (simple average)
        available_cols = [col for col in self.liquidity_data.columns if not self.liquidity_data[col].isna().all()]
        self.liquidity_data['Global_Liquidity_Index'] = self.liquidity_data[available_cols].mean(axis=1)
        # Calculate returns
        self.liquidity_data['Liquidity_Return'] = self.liquidity_data['Global_Liquidity_Index'].pct_change()
        # Resample to monthly (end of month)
        self.liquidity_data = self.liquidity_data.resample('M').last()
        # --- Patch: Forward-fill last value up to end_date month if needed ---
        last_month = self.liquidity_data.index[-1]
        target_month = pd.to_datetime(self.end_date).replace(day=1)
        if last_month < target_month:
            # Create new monthly index up to end_date month
            new_index = pd.date_range(self.liquidity_data.index[0], target_month, freq='M')
            self.liquidity_data = self.liquidity_data.reindex(new_index)
            self.liquidity_data = self.liquidity_data.ffill()
    def create_dashboard(self):
        """Create dashboard: (1) BTC & liquidity, (2) DOGE & liquidity, (3) simple correlation box at bottom. Save as m2.png."""
        if self.merged_data is None:
            print("No merged data to plot.")
            return
        import matplotlib.pyplot as plt
        import numpy as np
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle('Global Liquidity vs BTC & DOGE', fontsize=16, fontweight='bold')

        # --- Plot 1: BTC and Liquidity ---
        ax1 = axes[0]
        ax1_twin = ax1.twinx()
        ax1.plot(self.merged_data.index, self.merged_data['Global_Liquidity_Index'], 'red', linewidth=2, label='Liquidity', alpha=0.8)
        ax1.set_ylabel('Global Liquidity (USD)', color='red')
        if 'BTC_Price' in self.merged_data.columns:
            ax1_twin.plot(self.merged_data.index, self.merged_data['BTC_Price'], 'orange', linewidth=2, label='BTC', alpha=0.7)
        ax1_twin.set_ylabel('BTC Price (USD)', color='orange')
        ax1.set_title('BTC and Global Liquidity')
        ax1.legend(['Liquidity'], loc='upper left')
        ax1_twin.legend(['BTC'], loc='upper right')
        ax1.grid(True, alpha=0.3)

        # --- Plot 2: DOGE and Liquidity ---
        ax2 = axes[1]
        ax2_twin = ax2.twinx()
        ax2.plot(self.merged_data.index, self.merged_data['Global_Liquidity_Index'], 'red', linewidth=2, label='Liquidity', alpha=0.8)
        ax2.set_ylabel('Global Liquidity (USD)', color='red')
        if 'DOGE_Price' in self.merged_data.columns:
            ax2_twin.plot(self.merged_data.index, self.merged_data['DOGE_Price'], 'gray', linewidth=2, label='DOGE', alpha=0.7)
        ax2_twin.set_ylabel('DOGE Price (USD)', color='gray')
        ax2.set_title('DOGE and Global Liquidity')
        ax2.legend(['Liquidity'], loc='upper left')
        ax2_twin.legend(['DOGE'], loc='upper right')
        ax2.grid(True, alpha=0.3)

        # --- Simple correlation box at bottom ---
        btc_corr = self.merged_data['Global_Liquidity_Index'].corr(self.merged_data['BTC_Price']) if 'BTC_Price' in self.merged_data.columns else np.nan
        doge_corr = self.merged_data['Global_Liquidity_Index'].corr(self.merged_data['DOGE_Price']) if 'DOGE_Price' in self.merged_data.columns else np.nan
        box_text = f"BTC   {btc_corr:.3f}\nDOGE  {doge_corr:.3f}"
        # Place a box at the center bottom
        fig.text(0.5, 0.01, box_text, ha='center', va='bottom', fontsize=22, fontweight='bold', bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=1.0', linewidth=2))

        plt.subplots_adjust(bottom=0.18)
        plt.tight_layout(rect=[0, 0.08, 1, 0.96])
        plt.savefig('m2.png', dpi=200, bbox_inches='tight')
        plt.show()

    def load_crypto_data(self):
        """Load BTC and DOGE data from CSVs in datasets folder"""
        print("\n₿ LOADING CRYPTOCURRENCY DATA (BTC & DOGE from CSV)")
        print("=" * 40)
        import os
        crypto_data = {}
        base_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'datasets')
        files = {'BTC': 'btc_yf.csv', 'DOGE': 'doge_yf.csv'}
        for symbol in self.cryptos:
            file_path = os.path.join(base_path, files[symbol])
            try:
                print(f"📈 Loading {symbol} from {file_path} ...")
                df = pd.read_csv(file_path)
                # Standardize columns and parse date
                if 'Date' in df.columns:
                    df['Date'] = pd.to_datetime(df['Date'])
                    df = df[(df['Date'] >= self.start_date) & (df['Date'] <= self.end_date)]
                    df = df.set_index('Date')
                else:
                    raise ValueError('No Date column in CSV')
                # Use Close price and ensure float
                close_col = 'Close'
                if close_col not in df.columns:
                    # Try fallback for DOGE (multiindex header)
                    close_col = [c for c in df.columns if 'Close' in c][0]
                df[close_col] = pd.to_numeric(df[close_col], errors='coerce')
                crypto_data[f'{symbol}_Price'] = df[close_col]
                crypto_data[f'{symbol}_Return'] = df[close_col].pct_change()
                print(f"   ✅ {len(df)} daily observations")
            except Exception as e:
                print(f"   ❌ Error loading {symbol}: {e}")
        # Resample to monthly (last value of month)
        if crypto_data:
            df = pd.DataFrame(crypto_data)
            df = df.resample('M').last()
            # --- Patch: Forward-fill last value up to end_date month if needed ---
            last_month = df.index[-1]
            target_month = pd.to_datetime(self.end_date).replace(day=1)
            if last_month < target_month:
                new_index = pd.date_range(df.index[0], target_month, freq='M')
                df = df.reindex(new_index)
                df = df.ffill()
            self.crypto_data = df
            print(f"\n✅ Loaded BTC & DOGE monthly data from CSV")
        else:
            print("❌ No crypto data loaded")

    def merge_and_analyze(self):
        """Merge data and run analysis"""
        if self.liquidity_data is None or self.crypto_data is None:
            print("❌ Missing data for analysis")
            return

        print("\n🔗 MERGING DATA AND ANALYZING...")
        print("=" * 40)

        # Ensure both indices are tz-naive (remove timezone info if present)
        liq_idx = self.liquidity_data.index
        crypto_idx = self.crypto_data.index
        if hasattr(liq_idx, 'tz') and liq_idx.tz is not None:
            self.liquidity_data.index = self.liquidity_data.index.tz_localize(None)
        if hasattr(crypto_idx, 'tz') and crypto_idx.tz is not None:
            self.crypto_data.index = self.crypto_data.index.tz_localize(None)

        # Merge datasets
        self.merged_data = self.liquidity_data.join(self.crypto_data, how='inner').dropna()

        if len(self.merged_data) == 0:
            print("❌ No overlapping data found")
            return

        print(f"✅ Merged dataset: {len(self.merged_data)} observations")
        print(f"   Period: {self.merged_data.index.min().strftime('%Y-%m')} to {self.merged_data.index.max().strftime('%Y-%m')}")

        # Calculate correlations (only price vs liquidity)
        price_cols = [col for col in self.merged_data.columns if '_Price' in col]
        correlations = {}
        print(f"\n📊 CORRELATION ANALYSIS")
        print("-" * 30)
        print("PRICE vs LIQUIDITY:")
        for col in price_cols:
            corr = self.merged_data['Global_Liquidity_Index'].corr(self.merged_data[col])
            crypto_name = col.replace('_Price', '')
            correlations[f'{crypto_name}_price'] = corr
            strength = "🔥" if abs(corr) > 0.7 else "🟢" if abs(corr) > 0.5 else "🟡" if abs(corr) > 0.3 else "🔴"
            print(f"  {crypto_name:>5}: {corr:>6.3f} {strength}")
        return correlations


def main():
    """Run the complete analysis"""
    print("🚀 MINIMAL GLOBAL LIQUIDITY vs CRYPTO ANALYSIS")
    print("="*50)
    
    analyzer = MinimalLiquidityAnalyzer()
    
    # Load data
    analyzer.load_liquidity_data()
    analyzer.load_crypto_data()
    
    # Analyze
    correlations = analyzer.merge_and_analyze()
    
    # Visualize
    analyzer.create_dashboard()
    
    # Export and summarize
    analyzer.export_data()
    analyzer.summary_report()
    
    return analyzer

if __name__ == "__main__":
    analyzer = main()