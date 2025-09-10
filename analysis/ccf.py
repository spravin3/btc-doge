import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.tsa.stattools import grangercausalitytests, adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox
import warnings
warnings.filterwarnings('ignore')

# Set style for professional plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class CryptoLeadLagAnalyzer:
    def __init__(self):
        self.btc_data = None
        self.doge_data = None
        self.merged_data = None
        self.results = {}
        
    def load_data(self, btc_file, doge_file, data_type='daily'):
        """Load and preprocess cryptocurrency data"""
        print(f"Loading {data_type} data...")

        # Load data
        self.btc_data = pd.read_csv(btc_file)
        self.doge_data = pd.read_csv(doge_file)

        # Convert Close columns to numeric
        self.btc_data['Close'] = pd.to_numeric(self.btc_data['Close'], errors='coerce')
        self.doge_data['Close'] = pd.to_numeric(self.doge_data['Close'], errors='coerce')

        # Convert date column
        if data_type == 'daily':
            self.btc_data['Date'] = pd.to_datetime(self.btc_data['Date'])
            self.doge_data['Date'] = pd.to_datetime(self.doge_data['Date'])
        else:  # hourly
            self.btc_data['Date'] = pd.to_datetime(self.btc_data['timestamp'])
            self.doge_data['Date'] = pd.to_datetime(self.doge_data['timestamp'])

        # Calculate returns
        self.btc_data['BTC_return'] = self.btc_data['Close'].pct_change()
        self.doge_data['DOGE_return'] = self.doge_data['Close'].pct_change()

        # Calculate log returns (more statistically stable)
        self.btc_data['BTC_log_return'] = np.log(self.btc_data['Close']).diff()
        self.doge_data['DOGE_log_return'] = np.log(self.doge_data['Close']).diff()

        # Merge datasets
        self.merged_data = pd.merge(
            self.btc_data[['Date', 'Close', 'BTC_return', 'BTC_log_return']].rename(columns={'Close': 'BTC_Close'}),
            self.doge_data[['Date', 'Close', 'DOGE_return', 'DOGE_log_return']].rename(columns={'Close': 'DOGE_Close'}),
            on='Date', how='inner'
        ).dropna()

        print(f"Data loaded: {len(self.merged_data)} observations from {self.merged_data['Date'].min()} to {self.merged_data['Date'].max()}")
        
    def cross_correlation_analysis(self, max_lags=20, return_type='log'):
        """Perform Cross-Correlation Function analysis"""
        print("\n" + "="*50)
        print("CROSS-CORRELATION ANALYSIS")
        print("="*50)
        
        # Select return series
        if return_type == 'log':
            btc_series = self.merged_data['BTC_log_return'].values
            doge_series = self.merged_data['DOGE_log_return'].values
        else:
            btc_series = self.merged_data['BTC_return'].values
            doge_series = self.merged_data['DOGE_return'].values
        
        # Remove any remaining NaN values
        mask = ~(np.isnan(btc_series) | np.isnan(doge_series))
        btc_clean = btc_series[mask]
        doge_clean = doge_series[mask]
        
        # Calculate cross-correlation
        lags = range(-max_lags, max_lags + 1)
        correlations = []
        
        for lag in lags:
            if lag < 0:
                # Negative lag: BTC leads DOGE (BTC(t+|lag|) vs DOGE(t))
                corr = np.corrcoef(btc_clean[-lag:], doge_clean[:lag])[0, 1]
            elif lag > 0:
                # Positive lag: DOGE leads BTC (DOGE(t+lag) vs BTC(t))
                corr = np.corrcoef(doge_clean[lag:], btc_clean[:-lag])[0, 1]
            else:
                # Zero lag: contemporaneous correlation
                corr = np.corrcoef(btc_clean, doge_clean)[0, 1]
            
            correlations.append(corr)
        
        # Find peak correlation and corresponding lag
        max_corr_idx = np.argmax(np.abs(correlations))
        peak_lag = lags[max_corr_idx]
        peak_corr = correlations[max_corr_idx]
        
        # Store results
        self.results['ccf'] = {
            'lags': lags,
            'correlations': correlations,
            'peak_lag': peak_lag,
            'peak_correlation': peak_corr
        }
        
        # Interpretation
        if peak_lag < 0:
            leader = "Bitcoin"
            follower = "Dogecoin"
            lead_days = abs(peak_lag)
        elif peak_lag > 0:
            leader = "Dogecoin"
            follower = "Bitcoin"
            lead_days = peak_lag
        else:
            leader = "Neither (contemporaneous)"
            follower = ""
            lead_days = 0
        
        print(f"Peak correlation: {peak_corr:.4f} at lag {peak_lag}")
        if peak_lag != 0:
            print(f"Interpretation: {leader} leads {follower} by {lead_days} period(s)")
        else:
            print("Interpretation: Prices move contemporaneously")
        
        return self.results['ccf']
    
    def granger_causality_test(self, max_lags=10, return_type='log'):
        """Perform Granger Causality tests"""
        print("\n" + "="*50)
        print("GRANGER CAUSALITY ANALYSIS")
        print("="*50)
        
        # Prepare data
        if return_type == 'log':
            test_data = self.merged_data[['DOGE_log_return', 'BTC_log_return']].dropna()
        else:
            test_data = self.merged_data[['DOGE_return', 'BTC_return']].dropna()
        
        # Test stationarity first
        print("Testing for stationarity...")
        for col in test_data.columns:
            adf_stat, adf_pvalue = adfuller(test_data[col])[0:2]
            print(f"{col}: ADF statistic = {adf_stat:.4f}, p-value = {adf_pvalue:.4f}")
            if adf_pvalue < 0.05:
                print(f"  → {col} is stationary")
            else:
                print(f"  → {col} may not be stationary")
        
        print("\n" + "-"*40)
        print("GRANGER CAUSALITY TESTS")
        print("-"*40)
        
        # Test 1: Does DOGE Granger-cause BTC?
        print("\n1. Testing: Does DOGECOIN Granger-cause BITCOIN?")
        print("   H0: DOGE does not Granger-cause BTC")
        print("   H1: DOGE Granger-causes BTC")
        
        try:
            gc_test_doge_btc = grangercausalitytests(test_data[['BTC_log_return', 'DOGE_log_return']], 
                                                   maxlag=max_lags, verbose=False)
            
            # Extract p-values for different lags
            doge_causes_btc_results = {}
            for lag in range(1, max_lags + 1):
                if lag in gc_test_doge_btc:
                    p_value = gc_test_doge_btc[lag][0]['ssr_ftest'][1]  # F-test p-value
                    doge_causes_btc_results[lag] = p_value
                    significance = "***" if p_value < 0.01 else "**" if p_value < 0.05 else "*" if p_value < 0.1 else ""
                    print(f"   Lag {lag}: p-value = {p_value:.4f} {significance}")
            
            # Find best lag
            min_p_lag_doge = min(doge_causes_btc_results.keys(), key=lambda k: doge_causes_btc_results[k])
            min_p_value_doge = doge_causes_btc_results[min_p_lag_doge]
            
        except Exception as e:
            print(f"   Error in test: {e}")
            doge_causes_btc_results = {}
            min_p_value_doge = 1.0
        
        # Test 2: Does BTC Granger-cause DOGE?
        print("\n2. Testing: Does BITCOIN Granger-cause DOGECOIN?")
        print("   H0: BTC does not Granger-cause DOGE")
        print("   H1: BTC Granger-causes DOGE")
        
        try:
            gc_test_btc_doge = grangercausalitytests(test_data[['DOGE_log_return', 'BTC_log_return']], 
                                                   maxlag=max_lags, verbose=False)
            
            # Extract p-values for different lags
            btc_causes_doge_results = {}
            for lag in range(1, max_lags + 1):
                if lag in gc_test_btc_doge:
                    p_value = gc_test_btc_doge[lag][0]['ssr_ftest'][1]  # F-test p-value
                    btc_causes_doge_results[lag] = p_value
                    significance = "***" if p_value < 0.01 else "**" if p_value < 0.05 else "*" if p_value < 0.1 else ""
                    print(f"   Lag {lag}: p-value = {p_value:.4f} {significance}")
            
            # Find best lag
            min_p_lag_btc = min(btc_causes_doge_results.keys(), key=lambda k: btc_causes_doge_results[k])
            min_p_value_btc = btc_causes_doge_results[min_p_lag_btc]
            
        except Exception as e:
            print(f"   Error in test: {e}")
            btc_causes_doge_results = {}
            min_p_value_btc = 1.0
        
        # Store results
        self.results['granger'] = {
            'doge_causes_btc': doge_causes_btc_results,
            'btc_causes_doge': btc_causes_doge_results,
            'min_p_doge': min_p_value_doge,
            'min_p_btc': min_p_value_btc
        }
        
        # Summary interpretation
        print("\n" + "-"*40)
        print("GRANGER CAUSALITY SUMMARY")
        print("-"*40)
        
        alpha = 0.05
        if min_p_value_doge < alpha and min_p_value_btc < alpha:
            print("→ BIDIRECTIONAL CAUSALITY: Both cryptocurrencies Granger-cause each other")
        elif min_p_value_doge < alpha:
            print("→ DOGECOIN LEADS: DOGE Granger-causes BTC (DOGE is leading indicator)")
        elif min_p_value_btc < alpha:
            print("→ BITCOIN LEADS: BTC Granger-causes DOGE (BTC is leading indicator)")
        else:
            print("→ NO CAUSALITY: Neither cryptocurrency Granger-causes the other")
        
        return self.results['granger']
    
    def period_analysis(self, periods=None):
        """Analyze different market periods"""
        if periods is None:
            periods = {
                'Pre-meme (2019-2020)': ('2019-01-01', '2020-12-31'),
                'Meme season (2021)': ('2021-01-01', '2021-12-31'),
                'Crypto winter (2022-2023)': ('2022-01-01', '2023-12-31'),
                'ETF era (2024-2025)': ('2024-01-01', '2025-12-31')
            }
        
        print("\n" + "="*50)
        print("PERIOD-SPECIFIC ANALYSIS")
        print("="*50)
        
        period_results = {}
        
        for period_name, (start_date, end_date) in periods.items():
            print(f"\n--- {period_name} ---")
            
            # Filter data for period
            period_data = self.merged_data[
                (self.merged_data['Date'] >= start_date) & 
                (self.merged_data['Date'] <= end_date)
            ].copy()
            
            if len(period_data) < 30:  # Need sufficient data
                print(f"Insufficient data for {period_name} ({len(period_data)} observations)")
                continue
            
            # Save original data
            original_data = self.merged_data.copy()
            
            # Temporarily set period data
            self.merged_data = period_data
            
            try:
                # Run analysis for this period
                ccf_results = self.cross_correlation_analysis(max_lags=10, return_type='log')
                granger_results = self.granger_causality_test(max_lags=5, return_type='log')
                
                period_results[period_name] = {
                    'ccf': ccf_results,
                    'granger': granger_results,
                    'n_obs': len(period_data)
                }
                
            except Exception as e:
                print(f"Error analyzing {period_name}: {e}")
                period_results[period_name] = None
            
            # Restore original data
            self.merged_data = original_data
        
        self.results['periods'] = period_results
        return period_results
    
    def plot_results(self):
        """Create comprehensive visualization"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Dogecoin vs Bitcoin: Lead-Lag Analysis', fontsize=16, fontweight='bold')

        # Plot 1: Price series
        ax1 = axes[0, 0]
        ax1_twin = ax1.twinx()

        ax1.plot(self.merged_data['Date'], self.merged_data['BTC_Close'], 'orange', label='Bitcoin', linewidth=1.5)
        ax1_twin.plot(self.merged_data['Date'], self.merged_data['DOGE_Close'], 'blue', label='Dogecoin', linewidth=1.5)

        ax1.set_ylabel('Bitcoin Price ($)', color='orange')
        ax1_twin.set_ylabel('Dogecoin Price ($)', color='blue')
        ax1.set_title('Price Series Over Time')
        ax1.grid(True, alpha=0.3)

        # Plot 2: Cross-correlation
        if 'ccf' in self.results:
            ax2 = axes[0, 1]
            ccf = self.results['ccf']
            ax2.plot(ccf['lags'], ccf['correlations'], 'purple', linewidth=2)
            ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)
            ax2.axvline(x=0, color='red', linestyle='--', alpha=0.5, label='Contemporaneous')
            ax2.axvline(x=ccf['peak_lag'], color='green', linestyle='--', alpha=0.7, 
                       label=f'Peak at lag {ccf["peak_lag"]}')
            ax2.set_xlabel('Lag (Negative = BTC leads, Positive = DOGE leads)')
            ax2.set_ylabel('Correlation')
            ax2.set_title('Cross-Correlation Function')
            ax2.legend()
            ax2.grid(True, alpha=0.3)

        # Plot 3: Returns correlation
        ax3 = axes[1, 0]
        ax3.scatter(self.merged_data['BTC_log_return'], self.merged_data['DOGE_log_return'], 
                   alpha=0.6, s=20)
        correlation = np.corrcoef(self.merged_data['BTC_log_return'].dropna(), 
                                self.merged_data['DOGE_log_return'].dropna())[0, 1]
        ax3.set_xlabel('Bitcoin Log Returns')
        ax3.set_ylabel('Dogecoin Log Returns')
        ax3.set_title(f'Returns Correlation (r = {correlation:.3f})')
        ax3.grid(True, alpha=0.3)

        # Plot 4: Period comparison (if available)
        if 'periods' in self.results:
            ax4 = axes[1, 1]
            periods = []
            peak_lags = []
            correlations = []

            for period_name, results in self.results['periods'].items():
                if results and 'ccf' in results:
                    periods.append(period_name.split('(')[0].strip())
                    peak_lags.append(results['ccf']['peak_lag'])
                    correlations.append(abs(results['ccf']['peak_correlation']))

            if periods:
                bars = ax4.bar(range(len(periods)), peak_lags, color=['red' if x < 0 else 'green' for x in peak_lags])
                ax4.set_xticks(range(len(periods)))
                ax4.set_xticklabels(periods, rotation=45, ha='right')
                ax4.set_ylabel('Peak Lag (Negative = BTC leads)')
                ax4.set_title('Leading Indicator by Period')
                ax4.axhline(y=0, color='black', linestyle='-', alpha=0.5)
                ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('ccf.png', dpi=200)
        plt.show()
    
    def generate_business_summary(self):
        """Generate executive summary for business stakeholders"""
        print("\n" + "="*60)
        print("EXECUTIVE SUMMARY FOR BUSINESS STAKEHOLDERS")
        print("="*60)
        
        print("\n🎯 KEY QUESTION: Is Dogecoin a leading indicator for Bitcoin?")
        
        # Main findings
        if 'ccf' in self.results and 'granger' in self.results:
            ccf = self.results['ccf']
            granger = self.results['granger']
            
            print(f"\n📊 MAIN FINDINGS:")
            print(f"• Peak correlation: {ccf['peak_correlation']:.3f} at lag {ccf['peak_lag']}")
            
            if ccf['peak_lag'] < 0:
                print(f"• Bitcoin leads Dogecoin by {abs(ccf['peak_lag'])} period(s)")
                answer = "❌ NO - Bitcoin is the leading indicator"
            elif ccf['peak_lag'] > 0:
                print(f"• Dogecoin leads Bitcoin by {ccf['peak_lag']} period(s)")
                answer = "✅ YES - Dogecoin is the leading indicator"
            else:
                print("• Prices move contemporaneously (no clear leader)")
                answer = "⚖️ MIXED - No clear leading relationship"
            
            # Granger causality interpretation
            min_p_doge = granger.get('min_p_doge', 1.0)
            min_p_btc = granger.get('min_p_btc', 1.0)
            
            print(f"\n🔍 STATISTICAL VALIDATION (Granger Causality):")
            if min_p_doge < 0.05:
                print("• Dogecoin statistically predicts Bitcoin movements ✓")
            else:
                print("• Dogecoin does NOT statistically predict Bitcoin movements ✗")
            
            if min_p_btc < 0.05:
                print("• Bitcoin statistically predicts Dogecoin movements ✓")
            else:
                print("• Bitcoin does NOT statistically predict Dogecoin movements ✗")
        
        print(f"\n🎯 ANSWER TO KEY QUESTION: {answer}")
        
        print("\n💼 BUSINESS IMPLICATIONS:")
        print("• Trading Strategy: Use the leading indicator for market timing")
        print("• Risk Management: Monitor correlation changes across market cycles")
        print("• Portfolio Allocation: Consider lead-lag relationships in crypto exposure")
        print("• Market Intelligence: Track sentiment flows between assets")
        
        if 'periods' in self.results:
            print("\n📈 MARKET CYCLE INSIGHTS:")
            for period_name, results in self.results['periods'].items():
                if results and 'ccf' in results:
                    lag = results['ccf']['peak_lag']
                    if lag < 0:
                        leader = "Bitcoin"
                    elif lag > 0:
                        leader = "Dogecoin"
                    else:
                        leader = "Contemporaneous"
                    print(f"• {period_name}: {leader} leads")

# Main execution function
def run_crypto_analysis():
    """Run the complete analysis"""
    analyzer = CryptoLeadLagAnalyzer()
    
    # Load daily data (adjust file paths as needed)
    try:
        analyzer.load_data('btc_yf.csv', 'doge_yf.csv', data_type='daily')
    except FileNotFoundError:
        print("Daily data files not found. Creating sample analysis with placeholder data...")
        # Create sample data for demonstration
        dates = pd.date_range(start='2019-01-01', end='2025-08-31', freq='D')
        np.random.seed(42)
        
        # Generate correlated sample data
        n = len(dates)
        btc_returns = np.random.normal(0.001, 0.04, n)
        doge_returns = 0.7 * btc_returns + np.random.normal(0, 0.06, n)  # DOGE follows BTC with noise
        
        btc_prices = 100 * np.exp(np.cumsum(btc_returns))
        doge_prices = 0.1 * np.exp(np.cumsum(doge_returns))
        
        sample_data = pd.DataFrame({
            'Date': dates,
            'BTC_Close': btc_prices,
            'DOGE_Close': doge_prices
        })
        sample_data['BTC_log_return'] = np.log(sample_data['BTC_Close']).diff()
        sample_data['DOGE_log_return'] = np.log(sample_data['DOGE_Close']).diff()
        sample_data['BTC_return'] = sample_data['BTC_Close'].pct_change()
        sample_data['DOGE_return'] = sample_data['DOGE_Close'].pct_change()
        
        analyzer.merged_data = sample_data.dropna()
        print("Using sample data for demonstration...")
    
    # Run cross-correlation analysis
    analyzer.cross_correlation_analysis()
    
    # Run Granger causality tests
    analyzer.granger_causality_test()
    
    # Analyze different periods
    analyzer.period_analysis()
    
    # Generate visualizations
    analyzer.plot_results()
    
    # Generate business summary
    analyzer.generate_business_summary()
    
    return analyzer

# Run the analysis
if __name__ == "__main__":
    analyzer = run_crypto_analysis()