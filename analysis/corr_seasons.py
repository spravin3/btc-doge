import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class CryptoNewsCorrelationAnalyzer:
    def __init__(self):
        self.data = None
        self.correlation_matrix_returns = None
        self.correlation_matrix_prices = None
        
    def load_crypto_data(self, btc_file=None, doge_file=None):
        """Load and clean crypto price data - avoiding string issues"""
        print("Loading crypto price data...")
        
        try:
            import os
            root = os.path.dirname(os.path.dirname(__file__))
            btc_path = os.path.join(root, 'datasets', 'btc_yf.csv') if btc_file is None else btc_file
            doge_path = os.path.join(root, 'datasets', 'doge_yf.csv') if doge_file is None else doge_file
            btc_df = pd.read_csv(btc_path)
            doge_df = pd.read_csv(doge_path)
            
            # Clean and convert data types properly
            btc_df['Date'] = pd.to_datetime(btc_df['Date'], errors='coerce')
            doge_df['Date'] = pd.to_datetime(doge_df['Date'], errors='coerce')
            
            # Convert price columns to numeric, handling any string issues
            btc_df['Close'] = pd.to_numeric(btc_df['Close'].astype(str).str.replace(',', ''), errors='coerce')
            doge_df['Close'] = pd.to_numeric(doge_df['Close'].astype(str).str.replace(',', ''), errors='coerce')
            
            # Merge datasets
            merged = pd.merge(
                btc_df[['Date', 'Close']].rename(columns={'Close': 'BTC_Price'}),
                doge_df[['Date', 'Close']].rename(columns={'Close': 'DOGE_Price'}),
                on='Date', how='inner'
            )
            
            # Calculate returns (avoiding log of negative/zero values)
            merged['BTC_Return'] = merged['BTC_Price'].pct_change()
            merged['DOGE_Return'] = merged['DOGE_Price'].pct_change()
            
            # Add volatility measures
            merged['BTC_Volatility'] = merged['BTC_Return'].rolling(window=7).std()
            merged['DOGE_Volatility'] = merged['DOGE_Return'].rolling(window=7).std()
            
            # Clean data
            self.data = merged.dropna().reset_index(drop=True)
            print(f"✓ Loaded {len(self.data)} observations from {self.data['Date'].min().date()} to {self.data['Date'].max().date()}")
            
        except FileNotFoundError:
            print("⚠ Data files not found. Generating sample data for demonstration...")
            self._generate_sample_data()
    
    def _generate_sample_data(self):
        """Generate realistic sample data if files not available"""
        dates = pd.date_range(start='2019-01-01', end='2025-08-31', freq='D')
        np.random.seed(42)
        
        # Generate realistic crypto price movements
        n = len(dates)
        btc_returns = np.random.normal(0.001, 0.04, n)
        doge_returns = 0.6 * btc_returns + np.random.normal(0, 0.08, n)  # DOGE partially follows BTC
        
        btc_prices = 30000 * np.exp(np.cumsum(btc_returns))
        doge_prices = 0.05 * np.exp(np.cumsum(doge_returns))
        
        self.data = pd.DataFrame({
            'Date': dates,
            'BTC_Price': btc_prices,
            'DOGE_Price': doge_prices,
            'BTC_Return': btc_returns,
            'DOGE_Return': doge_returns
        })
        
        self.data['BTC_Volatility'] = self.data['BTC_Return'].rolling(window=7).std()
        self.data['DOGE_Volatility'] = self.data['DOGE_Return'].rolling(window=7).std()
        self.data = self.data.dropna().reset_index(drop=True)
    
    def calculate_period_correlations(self):
        """Calculate average correlation for each of the 4 periods (prices and returns)."""
        print("Calculating average correlation for each period (returns and prices)...")
        self.data['Period'] = self.data['Date'].apply(self._get_market_period)
        # Correlation for returns
        period_corrs_returns = self.data.groupby('Period').apply(
            lambda df: df['BTC_Return'].corr(df['DOGE_Return'])
        ).reset_index()
        period_corrs_returns.columns = ['Period', 'Correlation']
        self.correlation_matrix_returns = period_corrs_returns
        print("\nAverage correlation by period (returns):")
        print(self.correlation_matrix_returns.to_string(index=False))

        # Correlation for prices
        period_corrs_prices = self.data.groupby('Period').apply(
            lambda df: df['BTC_Price'].corr(df['DOGE_Price'])
        ).reset_index()
        period_corrs_prices.columns = ['Period', 'Correlation']
        self.correlation_matrix_prices = period_corrs_prices
        print("\nAverage correlation by period (prices):")
        print(self.correlation_matrix_prices.to_string(index=False))
    
    def _get_market_period(self, date):
        """Classify market periods for analysis"""
        if date < pd.Timestamp('2021-01-01'):
            return 'Pre-meme (2019-2020)'
        elif date < pd.Timestamp('2022-01-01'):
            return 'Meme season (2021)'
        elif date < pd.Timestamp('2024-01-01'):
            return 'Crypto winter (2022-2023)'
        else:
            return 'ETF era (2024-2025)'
    
    def plot_period_correlations(self):
        """Plot bar charts of average correlation for each period (prices and returns)."""
        if self.correlation_matrix_returns is None or self.correlation_matrix_prices is None:
            print("❌ No correlation data available. Run calculate_period_correlations() first.")
            return
        # Plot for returns
        plt.figure(figsize=(10,6))
        bars = plt.bar(self.correlation_matrix_returns['Period'], self.correlation_matrix_returns['Correlation'], color='royalblue')
        plt.title('BTC vs DOGE: Average Correlation by Market Period (Returns)', fontsize=16, fontweight='bold')
        plt.ylabel('Average Correlation')
        plt.ylim(-1, 1)
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2, yval, f'{yval:.2f}', ha='center', va='bottom', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig('corr_seasons_returns.png', dpi=300, bbox_inches='tight')
        plt.show()

        # Plot for prices
        plt.figure(figsize=(10,6))
        bars = plt.bar(self.correlation_matrix_prices['Period'], self.correlation_matrix_prices['Correlation'], color='darkorange')
        plt.title('BTC vs DOGE: Average Correlation by Market Period (Prices)', fontsize=16, fontweight='bold')
        plt.ylabel('Average Correlation')
        plt.ylim(-1, 1)
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2, yval, f'{yval:.2f}', ha='center', va='bottom', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig('corr_seasons_prices.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_business_insights(self):
        """Generate executive summary for stakeholders (for both returns and prices)"""
        if self.correlation_matrix_returns is None or self.correlation_matrix_prices is None:
            print("❌ No analysis results available.")
            return

        print("\n" + "="*70)
        print("📊 CRYPTO NEWS-PRICE CORRELATION: EXECUTIVE SUMMARY")
        print("="*70)

        # Returns
        print("\n--- Correlation of RETURNS ---")
        avg_corr = self.correlation_matrix_returns['Correlation'].mean()
        max_corr = self.correlation_matrix_returns['Correlation'].max()
        min_corr = self.correlation_matrix_returns['Correlation'].min()
        print(f"\n🎯 KEY METRICS (Returns):")
        print(f"• Average Correlation: {avg_corr:.3f}")
        print(f"• Maximum Correlation: {max_corr:.3f}")
        print(f"• Minimum Correlation: {min_corr:.3f}")
        print(f"\n📈 CORRELATION BY MARKET PERIOD (Returns):")
        period_stats = self.correlation_matrix_returns.groupby('Period')['Correlation'].agg(['mean', 'std']).round(3)
        for period, stats in period_stats.iterrows():
            print(f"• {period}: {stats['mean']:.3f} ± {stats['std']:.3f}")

        # Prices
        print("\n--- Correlation of PRICES ---")
        avg_corr_p = self.correlation_matrix_prices['Correlation'].mean()
        max_corr_p = self.correlation_matrix_prices['Correlation'].max()
        min_corr_p = self.correlation_matrix_prices['Correlation'].min()
        print(f"\n🎯 KEY METRICS (Prices):")
        print(f"• Average Correlation: {avg_corr_p:.3f}")
        print(f"• Maximum Correlation: {max_corr_p:.3f}")
        print(f"• Minimum Correlation: {min_corr_p:.3f}")
        print(f"\n📈 CORRELATION BY MARKET PERIOD (Prices):")
        period_stats_p = self.correlation_matrix_prices.groupby('Period')['Correlation'].agg(['mean', 'std']).round(3)
        for period, stats in period_stats_p.iterrows():
            print(f"• {period}: {stats['mean']:.3f} ± {stats['std']:.3f}")

        print(f"\n📊 CORRELATION INTERPRETATION GUIDE:")
        print("• 0.8+ = Very Strong (assets move almost identically)")
        print("• 0.6-0.8 = Strong (clear relationship, some independence)")  
        print("• 0.4-0.6 = Moderate (loose relationship)")
        print("• 0.2-0.4 = Weak (minimal relationship)")
        print("• <0.2 = Very Weak (essentially independent)")

        print(f"\n🎯 STRATEGIC RECOMMENDATIONS:")
        print("• Monitor correlation regime changes for risk management")
        print("• Use shorter windows (7-14d) for tactical trading decisions")
        print("• Use longer windows (60-90d) for strategic portfolio allocation")
        print("• Consider news sentiment analysis during high volatility periods")

def main():
    """Main execution function"""
    print("🚀 Starting Crypto News-Price Correlation Analysis")
    print("-" * 50)
    
    # Initialize analyzer
    analyzer = CryptoNewsCorrelationAnalyzer()
    
    # Load data
    analyzer.load_crypto_data()
    
    # Calculate and plot average correlation by period (returns and prices)
    analyzer.calculate_period_correlations()
    analyzer.plot_period_correlations()
    
    # Generate business insights
    analyzer.generate_business_insights()
    
    print(f"\n✅ Analysis complete! Check 'corr_seasons_returns.png' and 'corr_seasons_prices.png' for visualizations")

if __name__ == "__main__":
    main()