import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import time

class HourlyCryptoFetcher:
    """Fetch hourly crypto data for intraday leading indicator analysis"""
    
    def __init__(self):
        self.max_days_per_request = 60  # yfinance hourly data limitation

    def fetch_hourly_data(self, ticker, start_date, end_date, filename):
        """Fetch hourly data with automatic chunking to handle yfinance limits"""
        print(f"Fetching hourly {ticker} data from {start_date} to {end_date}...")
        
        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)
        today = pd.to_datetime(datetime.now().date())
        
        # Check if requested period is too far back (730 days limit for hourly data)
        max_days_back = 730
        if (today - start).days > max_days_back:
            print(f"❌ Requested period is more than 730 days ago. Yahoo Finance does not provide hourly data for this range.")
            print(f"   ➡️ Try using daily interval instead, or select a more recent period.")
            return None
        
        total_days = (end - start).days
        all_data = []
        current_start = start
        
        # Split into chunks if period is too long
        while current_start < end:
            current_end = min(current_start + timedelta(days=self.max_days_per_request), end)
            
            try:
                print(f"  Fetching chunk: {current_start.date()} to {current_end.date()}")
                
                # Download data from yfinance
                df = yf.download(ticker,
                               start=current_start.strftime('%Y-%m-%d'),
                               end=current_end.strftime('%Y-%m-%d'),
                               interval="1h",
                               progress=False)
                
                if df.empty:
                    print(f"    ⚠️ No data returned for this period")
                else:
                    df.reset_index(inplace=True)
                    # Always create Datetime column from index if missing or not valid
                    if 'Datetime' not in df.columns or not pd.api.types.is_datetime64_any_dtype(df['Datetime']):
                        if 'Date' in df.columns and pd.api.types.is_datetime64_any_dtype(df['Date']):
                            df['Datetime'] = df['Date']
                        else:
                            df['Datetime'] = pd.to_datetime(df.index, errors='coerce')
                    # Check for required columns before processing
                    required_cols = ["Datetime", "Open", "High", "Low", "Close", "Volume"]
                    missing_cols = [col for col in required_cols if col not in df.columns]
                    if missing_cols:
                        print(f"    ❌ Skipping chunk: missing columns {missing_cols}")
                    else:
                        df = df[required_cols]
                        all_data.append(df)
                        print(f"    ✅ Got {len(df)} hourly observations")
                
                # Small delay to be nice to the API
                time.sleep(0.5)
                
            except Exception as e:
                print(f"    ❌ Error fetching {current_start.date()}: {e}")
            
            current_start = current_end
        
        # Combine all chunks
        if all_data:
            combined_df = pd.concat(all_data, ignore_index=True)
            if 'Datetime' in combined_df.columns:
                combined_df['Datetime'] = pd.to_datetime(combined_df['Datetime'], errors='coerce')
                combined_df = combined_df.dropna(subset=['Datetime'])
                combined_df.drop_duplicates(subset=['Datetime'], inplace=True)
                combined_df.sort_values('Datetime', inplace=True)
            else:
                print("❌ Datetime column missing in final DataFrame. Saving raw data as-is.")
            combined_df.to_csv(filename, index=False)
            print(f"✅ Saved {filename} with {len(combined_df)} hourly observations")
            return combined_df
        else:
            print(f"❌ No data retrieved for {ticker}")
            return None

    def get_data_summary(self, df, ticker):
        """Print summary statistics of the fetched data"""
        if df is not None and not df.empty:
            print(f"\n📊 {ticker} Data Summary:")
            print(f"   • Total observations: {len(df)}")
            print(f"   • Date range: {df['Datetime'].min()} to {df['Datetime'].max()}")
            print(f"   • Price range: ${df['Close'].min():.4f} - ${df['Close'].max():.4f}")
            print(f"   • Average daily volume: {df['Volume'].mean():,.0f}")
            print(f"   • Missing values: {df.isnull().sum().sum()}")

def main():
    """Main execution - fetch hourly data for DOGE and BTC (last 720 days)"""
    print("🕐 HOURLY CRYPTO DATA FETCHER")
    print("="*50)
    
    fetcher = HourlyCryptoFetcher()
    
    # Calculate date range (720 days ago to today)
    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=720)).strftime('%Y-%m-%d')
    
    print(f"\n⏳ Fetching hourly data for last 720 days ({start_date} to {end_date})...")
    print(f"🎯 This will give us intraday granularity for leading indicator analysis")
    
    # Fetch DOGE data
    print(f"\n🐕 Fetching Dogecoin (DOGE) data...")
    doge_df = fetcher.fetch_hourly_data('DOGE-USD', start_date, end_date, 'doge_hourly_720d.csv')
    fetcher.get_data_summary(doge_df, 'DOGE-USD')
    
    # Fetch BTC data
    print(f"\n₿ Fetching Bitcoin (BTC) data...")
    btc_df = fetcher.fetch_hourly_data('BTC-USD', start_date, end_date, 'btc_hourly_720d.csv')
    fetcher.get_data_summary(btc_df, 'BTC-USD')
    
    print(f"\n✅ Hourly data fetch complete!")
    print(f"📂 Files saved: doge_hourly_720d.csv, btc_hourly_720d.csv")
    print(f"🔬 Ready for leading indicator analysis!")

if __name__ == "__main__":
    main()