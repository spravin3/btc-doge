import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import grangercausalitytests
from statsmodels.tsa.vector_ar.var_model import VAR
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class CryptoRelationshipAnalyzer:
    def __init__(self, btc_file, doge_file, events_file):
        self.load_data(btc_file, doge_file, events_file)
        self.prepare_data()
    
    def load_data(self, btc_file, doge_file, events_file):
        # Load hourly data
        self.btc = pd.read_csv(btc_file, parse_dates=['Date'])
        self.doge = pd.read_csv(doge_file, parse_dates=['Date'])
        self.events = pd.read_csv(events_file, parse_dates=['timestamp_utc'])
        
    def prepare_data(self):
        # Merge BTC and DOGE data
        btc_clean = self.btc[['Date', 'Close']].rename(columns={'Close': 'BTC_Close'})
        doge_clean = self.doge[['Date', 'Close']].rename(columns={'Close': 'DOGE_Close'})
        
        self.df = pd.merge(btc_clean, doge_clean, on='Date', how='inner').sort_values('Date')
        self.df['BTC_Close'] = pd.to_numeric(self.df['BTC_Close'], errors='coerce')
        self.df['DOGE_Close'] = pd.to_numeric(self.df['DOGE_Close'], errors='coerce')
        self.df = self.df.dropna()
        
        # Calculate returns (hourly and daily)
        self.df['BTC_ret_hourly'] = self.df['BTC_Close'].pct_change()
        self.df['DOGE_ret_hourly'] = self.df['DOGE_Close'].pct_change()
        
        # Daily returns (24-hour rolling)
        self.df['BTC_ret_daily'] = self.df['BTC_Close'].pct_change(24)
        self.df['DOGE_ret_daily'] = self.df['DOGE_Close'].pct_change(24)
        
        # Volatility measures
        self.df['BTC_vol'] = self.df['BTC_ret_hourly'].rolling(24).std() * np.sqrt(24)
        self.df['DOGE_vol'] = self.df['DOGE_ret_hourly'].rolling(24).std() * np.sqrt(24)
        
        self.df = self.df.dropna()
        print(f"Data loaded: {len(self.df)} hourly observations from {self.df['Date'].min()} to {self.df['Date'].max()}")

# Initialize analyzer
analyzer = CryptoRelationshipAnalyzer('btc_binance_hourly.csv', 'doge_binance_hourly.csv', 'events.csv')

def rolling_correlation_analysis(self, window_days=30, step_hours=24):
    """
    Calculate rolling correlations with different window sizes
    """
    window_hours = window_days * 24
    results = []
    
    # Start from first valid window
    start_idx = window_hours
    
    for i in range(start_idx, len(self.df), step_hours):
        window_data = self.df.iloc[i-window_hours:i]
        
        if len(window_data) < window_hours * 0.8:  # At least 80% data coverage
            continue
            
        end_date = window_data['Date'].iloc[-1]
        
        # Different correlation measures
        correlations = {
            'date': end_date,
            'pearson_hourly': window_data[['BTC_ret_hourly', 'DOGE_ret_hourly']].corr().iloc[0,1],
            'pearson_daily': window_data[['BTC_ret_daily', 'DOGE_ret_daily']].corr().iloc[0,1],
            'spearman_hourly': window_data[['BTC_ret_hourly', 'DOGE_ret_hourly']].corr(method='spearman').iloc[0,1],
            'vol_correlation': window_data[['BTC_vol', 'DOGE_vol']].corr().iloc[0,1],
        }
        
        # Cross-correlation at different lags (hours)
        ccf_results = self.calculate_cross_correlation(
            window_data['BTC_ret_hourly'].values, 
            window_data['DOGE_ret_hourly'].values, 
            max_lags=48
        )
        correlations.update(ccf_results)
        
        results.append(correlations)
    
    self.rolling_corr = pd.DataFrame(results)
    return self.rolling_corr

def calculate_cross_correlation(self, x, y, max_lags=48):
    """Calculate cross-correlation function"""
    n = len(x)
    x = (x - np.mean(x)) / np.std(x)
    y = (y - np.mean(y)) / np.std(y)
    
    correlations = np.correlate(x, y, mode='full')
    correlations = correlations / n
    
    # Get lags around zero
    middle = len(correlations) // 2
    start = max(0, middle - max_lags)
    end = min(len(correlations), middle + max_lags + 1)
    
    lags = np.arange(-max_lags, max_lags + 1)
    ccf = correlations[start:end]
    
    # Find optimal lag
    max_ccf_idx = np.argmax(np.abs(ccf))
    optimal_lag = lags[max_ccf_idx]
    max_ccf = ccf[max_ccf_idx]
    
    return {
        'ccf_max': max_ccf,
        'optimal_lag_hours': optimal_lag,
        'ccf_lag_0': ccf[max_lags],  # Same-time correlation
        'ccf_lag_1': ccf[max_lags + 1] if max_lags + 1 < len(ccf) else 0,
        'ccf_lag_neg1': ccf[max_lags - 1] if max_lags - 1 >= 0 else 0,
    }

# Add methods to class
CryptoRelationshipAnalyzer.rolling_correlation_analysis = rolling_correlation_analysis
CryptoRelationshipAnalyzer.calculate_cross_correlation = calculate_cross_correlation

# Run rolling analysis
rolling_results = analyzer.rolling_correlation_analysis(window_days=30, step_hours=24)
print(f"Rolling correlation analysis complete: {len(rolling_results)} windows analyzed")

# After running the rolling correlation analysis, add this:

def display_rolling_results(self):
    """Display summary statistics and plots of rolling correlation analysis"""
    
    if not hasattr(self, 'rolling_corr') or len(self.rolling_corr) == 0:
        print("No rolling correlation results found!")
        return
    
    print("\n" + "="*60)
    print("ROLLING CORRELATION ANALYSIS RESULTS")
    print("="*60)
    
    # Summary statistics
    print(f"\nAnalysis Period: {self.rolling_corr['date'].min()} to {self.rolling_corr['date'].max()}")
    print(f"Number of 30-day windows: {len(self.rolling_corr)}")
    
    print("\nCORRELATION STATISTICS:")
    print("-" * 40)
    
    corr_stats = self.rolling_corr[['pearson_hourly', 'pearson_daily', 'spearman_hourly', 'vol_correlation']].describe()
    print(corr_stats.round(4))
    
    print("\nCROSS-CORRELATION LAG ANALYSIS:")
    print("-" * 40)
    lag_stats = self.rolling_corr[['optimal_lag_hours', 'ccf_max']].describe()
    print(lag_stats.round(4))
    
    # Leading indicator analysis
    print("\nLEADING INDICATOR BREAKDOWN:")
    print("-" * 40)
    btc_leads = (self.rolling_corr['optimal_lag_hours'] < -2).sum()
    doge_leads = (self.rolling_corr['optimal_lag_hours'] > 2).sum()
    simultaneous = (np.abs(self.rolling_corr['optimal_lag_hours']) <= 2).sum()
    
    total = len(self.rolling_corr)
    print(f"BTC leads DOGE (>2h): {btc_leads} windows ({btc_leads/total*100:.1f}%)")
    print(f"DOGE leads BTC (>2h): {doge_leads} windows ({doge_leads/total*100:.1f}%)")
    print(f"Simultaneous (±2h): {simultaneous} windows ({simultaneous/total*100:.1f}%)")
    
    # Extreme correlations
    print("\nEXTREME CORRELATION PERIODS:")
    print("-" * 40)
    
    # Highest correlations
    top_corr = self.rolling_corr.nlargest(5, 'pearson_hourly')[['date', 'pearson_hourly', 'optimal_lag_hours']]
    print("\nTOP 5 HIGHEST CORRELATIONS:")
    for _, row in top_corr.iterrows():
        print(f"{row['date'].strftime('%Y-%m-%d')}: {row['pearson_hourly']:.4f} (lag: {row['optimal_lag_hours']:.0f}h)")
    
    # Lowest correlations
    bottom_corr = self.rolling_corr.nsmallest(5, 'pearson_hourly')[['date', 'pearson_hourly', 'optimal_lag_hours']]
    print("\nTOP 5 LOWEST CORRELATIONS:")
    for _, row in bottom_corr.iterrows():
        print(f"{row['date'].strftime('%Y-%m-%d')}: {row['pearson_hourly']:.4f} (lag: {row['optimal_lag_hours']:.0f}h)")

def create_rolling_correlation_plots(self):
    """Create comprehensive rolling correlation visualizations"""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('DOGE-BTC Rolling Correlation Analysis (30-day windows)', fontsize=16, fontweight='bold')
    
    # 1. Rolling correlations over time
    axes[0,0].plot(self.rolling_corr['date'], self.rolling_corr['pearson_hourly'], 
                   label='Hourly Returns', linewidth=2, alpha=0.8)
    axes[0,0].plot(self.rolling_corr['date'], self.rolling_corr['pearson_daily'], 
                   label='Daily Returns', linewidth=2, alpha=0.8)
    axes[0,0].plot(self.rolling_corr['date'], self.rolling_corr['vol_correlation'], 
                   label='Volatility', linewidth=2, alpha=0.8)
    
    axes[0,0].set_title('Rolling Correlations Over Time')
    axes[0,0].set_ylabel('Correlation Coefficient')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    axes[0,0].axhline(y=0, color='black', linestyle='--', alpha=0.5)
    
    # Add shaded regions for major periods
    periods = [
        ('2021-01-01', '2021-12-31', 'Musk Era', 'red'),
        ('2022-01-01', '2023-12-31', 'Crypto Winter', 'blue'),
        ('2024-01-01', '2025-09-01', 'ETF Era', 'green')
    ]
    
    for start, end, label, color in periods:
        axes[0,0].axvspan(pd.to_datetime(start), pd.to_datetime(end), 
                         alpha=0.1, color=color, label=label)
    
    # 2. Cross-correlation lag analysis
    scatter = axes[0,1].scatter(self.rolling_corr['date'], self.rolling_corr['optimal_lag_hours'], 
                               c=self.rolling_corr['ccf_max'], cmap='RdBu_r', alpha=0.7, s=20)
    axes[0,1].set_title('Optimal Lag Analysis\n(Color = CCF strength)')
    axes[0,1].set_ylabel('Lag (Hours)\nNegative=BTC leads, Positive=DOGE leads')
    axes[0,1].axhline(y=0, color='red', linestyle='--', alpha=0.7, linewidth=2)
    axes[0,1].grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=axes[0,1])
    
    # 3. Distribution of correlations
    axes[0,2].hist(self.rolling_corr['pearson_hourly'], bins=50, alpha=0.7, density=True)
    axes[0,2].axvline(self.rolling_corr['pearson_hourly'].mean(), color='red', 
                     linestyle='--', linewidth=2, label=f'Mean: {self.rolling_corr["pearson_hourly"].mean():.3f}')
    axes[0,2].set_title('Distribution of Hourly Correlations')
    axes[0,2].set_xlabel('Correlation Coefficient')
    axes[0,2].set_ylabel('Density')
    axes[0,2].legend()
    axes[0,2].grid(True, alpha=0.3)
    
    # 4. Correlation vs Maximum CCF
    axes[1,0].scatter(self.rolling_corr['pearson_hourly'], self.rolling_corr['ccf_max'], alpha=0.6)
    axes[1,0].plot([-1, 1], [-1, 1], 'r--', alpha=0.5)
    axes[1,0].set_xlabel('Same-time Correlation')
    axes[1,0].set_ylabel('Maximum Cross-Correlation')
    axes[1,0].set_title('Same-time vs Lead-lag Correlation')
    axes[1,0].grid(True, alpha=0.3)
    
    # 5. Rolling correlation strength over time (colored by lag)
    lag_colors = np.where(self.rolling_corr['optimal_lag_hours'] < -2, 'red',    # BTC leads
                 np.where(self.rolling_corr['optimal_lag_hours'] > 2, 'blue',    # DOGE leads  
                         'green'))                                               # Simultaneous
    
    scatter2 = axes[1,1].scatter(self.rolling_corr['date'], np.abs(self.rolling_corr['pearson_hourly']), 
                                c=lag_colors, alpha=0.6, s=15)
    axes[1,1].set_title('Correlation Strength Over Time\n(Red=BTC leads, Blue=DOGE leads, Green=Simultaneous)')
    axes[1,1].set_ylabel('|Correlation|')
    axes[1,1].grid(True, alpha=0.3)
    
    # 6. Monthly aggregation
    monthly_data = self.rolling_corr.copy()
    monthly_data['year_month'] = monthly_data['date'].dt.to_period('M')
    monthly_avg = monthly_data.groupby('year_month').agg({
        'pearson_hourly': 'mean',
        'optimal_lag_hours': 'mean',
        'ccf_max': 'mean'
    }).reset_index()
    
    axes[1,2].bar(range(len(monthly_avg)), monthly_avg['pearson_hourly'], alpha=0.7)
    axes[1,2].set_title('Monthly Average Correlation')
    axes[1,2].set_ylabel('Average Correlation')
    axes[1,2].set_xlabel('Month')
    
    # Only show every 6th month label to avoid crowding
    tick_indices = range(0, len(monthly_avg), 6)
    axes[1,2].set_xticks(tick_indices)
    axes[1,2].set_xticklabels([str(monthly_avg.iloc[i]['year_month']) for i in tick_indices], 
                             rotation=45)
    axes[1,2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('rolling_correlation_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Additional detailed analysis
    self.create_period_comparison_plot()

def create_period_comparison_plot(self):
    """Compare correlations across different market periods"""
    
    periods = {
        'Pre-Musk (2019-2020)': ('2019-07-01', '2020-12-31'),
        'Musk Mania (2021)': ('2021-01-01', '2021-12-31'), 
        'Crypto Winter (2022-2023)': ('2022-01-01', '2023-12-31'),
        'ETF Era (2024-2025)': ('2024-01-01', '2025-09-01')
    }
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('DOGE-BTC Correlation by Market Period', fontsize=16, fontweight='bold')
    axes = axes.flatten()
    
    period_stats = []
    
    for i, (period_name, (start, end)) in enumerate(periods.items()):
        period_data = self.rolling_corr[
            (self.rolling_corr['date'] >= start) & 
            (self.rolling_corr['date'] <= end)
        ].copy()
        
        if len(period_data) == 0:
            axes[i].text(0.5, 0.5, f'{period_name}\nNo data available', 
                        ha='center', va='center', transform=axes[i].transAxes)
            continue
        
        # Plot correlation over time for this period
        axes[i].plot(period_data['date'], period_data['pearson_hourly'], 
                    linewidth=2, alpha=0.8, color='blue')
        axes[i].fill_between(period_data['date'], period_data['pearson_hourly'], 
                           alpha=0.3, color='blue')
        
        # Add statistics
        mean_corr = period_data['pearson_hourly'].mean()
        std_corr = period_data['pearson_hourly'].std()
        
        axes[i].axhline(y=mean_corr, color='red', linestyle='--', 
                       linewidth=2, label=f'Mean: {mean_corr:.3f}')
        axes[i].axhline(y=mean_corr + std_corr, color='orange', linestyle=':', 
                       alpha=0.7, label=f'±1 STD: {std_corr:.3f}')
        axes[i].axhline(y=mean_corr - std_corr, color='orange', linestyle=':', alpha=0.7)
        
        axes[i].set_title(f'{period_name}\nMean Corr: {mean_corr:.3f} ± {std_corr:.3f}')
        axes[i].set_ylabel('Correlation')
        axes[i].grid(True, alpha=0.3)
        axes[i].legend(fontsize=8)
        
        # Collect stats for summary
        period_stats.append({
            'Period': period_name,
            'Mean_Correlation': mean_corr,
            'Std_Correlation': std_corr,
            'Min_Correlation': period_data['pearson_hourly'].min(),
            'Max_Correlation': period_data['pearson_hourly'].max(),
            'Windows': len(period_data)
        })
    
    plt.tight_layout()
    plt.savefig('period_comparison_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print period comparison table
    print("\n" + "="*80)
    print("CORRELATION COMPARISON BY MARKET PERIOD")
    print("="*80)
    
    period_df = pd.DataFrame(period_stats)
    print(period_df.round(4).to_string(index=False))
    
    return period_df

# Add methods to the class
CryptoRelationshipAnalyzer.display_rolling_results = display_rolling_results
CryptoRelationshipAnalyzer.create_rolling_correlation_plots = create_rolling_correlation_plots
CryptoRelationshipAnalyzer.create_period_comparison_plot = create_period_comparison_plot

analyzer.display_rolling_results()
analyzer.create_rolling_correlation_plots()