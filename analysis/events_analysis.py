import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
from datetime import datetime, timedelta

class EventFocusedAnalyzer:
    """Focus on high-volatility periods and specific events for clearer signals"""
    
    def __init__(self, doge_file='doge_yf.csv', btc_file='btc_yf.csv'):
        self.load_data(doge_file, btc_file)
        self.identify_market_regimes()
    
    def load_data(self, doge_file, btc_file):
        """Load and prepare data"""
        doge = pd.read_csv(doge_file, parse_dates=['Date'], index_col='Date')
        btc = pd.read_csv(btc_file, parse_dates=['Date'], index_col='Date')
        
        self.data = pd.DataFrame({
            'doge_price': doge['Close'] if 'Close' in doge.columns else doge.iloc[:, -2],
            'btc_price': btc['Close'] if 'Close' in btc.columns else btc.iloc[:, -2]
        }).dropna()

        # Convert to numeric
        self.data['doge_price'] = pd.to_numeric(self.data['doge_price'], errors='coerce')
        self.data['btc_price'] = pd.to_numeric(self.data['btc_price'], errors='coerce')
        self.data = self.data.dropna(subset=['doge_price', 'btc_price'])

        # Calculate returns and volatility
        self.data['doge_ret'] = self.data['doge_price'].pct_change()
        self.data['btc_ret'] = self.data['btc_price'].pct_change()
        self.data['doge_vol'] = self.data['doge_ret'].rolling(7).std()
        self.data['btc_vol'] = self.data['btc_ret'].rolling(7).std()
        self.data['combined_vol'] = self.data['doge_vol'] + self.data['btc_vol']

        self.data.dropna(inplace=True)
        print(f"📊 Data loaded: {len(self.data)} days")
    
    def identify_market_regimes(self):
        """Identify different market conditions for focused analysis"""
        print("\n🎯 Identifying market regimes...")
        
        # Define key periods
        self.regimes = {}
        
        # 1. High volatility periods (top 20%)
        vol_threshold = self.data['combined_vol'].quantile(0.8)
        self.regimes['high_volatility'] = self.data[self.data['combined_vol'] > vol_threshold]
        
        # 2. Bull runs (both assets gaining >20% over 30 days)
        doge_30d_ret = self.data['doge_price'].pct_change(30)
        btc_30d_ret = self.data['btc_price'].pct_change(30)
        bull_condition = (doge_30d_ret > 0.2) & (btc_30d_ret > 0.2)
        self.regimes['bull_runs'] = self.data[bull_condition]
        
        # 3. Bear markets (both assets losing >15% over 30 days)
        bear_condition = (doge_30d_ret < -0.15) & (btc_30d_ret < -0.15)
        self.regimes['bear_markets'] = self.data[bear_condition]
        
        # 4. DOGE-specific events (DOGE moving >10% while BTC <5%)
        doge_specific = (abs(self.data['doge_ret']) > 0.1) & (abs(self.data['btc_ret']) < 0.05)
        self.regimes['doge_specific'] = self.data[doge_specific]
        
        # 5. Major market events (both moving >5% same day)
        major_events = (abs(self.data['doge_ret']) > 0.05) & (abs(self.data['btc_ret']) > 0.05)
        self.regimes['major_events'] = self.data[major_events]
        
        # Print regime summary
        for regime, data in self.regimes.items():
            print(f"   📈 {regime}: {len(data)} days ({len(data)/len(self.data)*100:.1f}%)")
    
    def analyze_regime_correlations(self):
        """Analyze correlations within each market regime"""
        print("\n🔍 Analyzing correlations by market regime...")
        
        regime_results = {}
        
        for regime_name, regime_data in self.regimes.items():
            if len(regime_data) < 10:  # Need minimum data
                continue
                
            # Calculate correlations for this regime
            corr = pearsonr(regime_data['doge_ret'], regime_data['btc_ret'])[0]
            
            # Cross-correlation analysis for this regime
            cross_corr = {}
            for lag in [-3, -2, -1, 0, 1, 2, 3]:
                if abs(lag) < len(regime_data):
                    if lag < 0:
                        cc = pearsonr(regime_data['doge_ret'][:-abs(lag)], 
                                     regime_data['btc_ret'][abs(lag):])[0]
                    elif lag > 0:
                        cc = pearsonr(regime_data['doge_ret'][lag:], 
                                     regime_data['btc_ret'][:-lag])[0]
                    else:
                        cc = corr
                    cross_corr[lag] = cc
            
            optimal_lag = max(cross_corr.keys(), key=lambda k: abs(cross_corr[k]))
            
            regime_results[regime_name] = {
                'correlation': corr,
                'cross_corr': cross_corr,
                'optimal_lag': optimal_lag,
                'max_cross_corr': cross_corr[optimal_lag],
                'days': len(regime_data),
                'start_date': regime_data.index[0],
                'end_date': regime_data.index[-1]
            }
            
            print(f"\n📊 {regime_name.upper()}:")
            print(f"   Correlation: {corr:.4f}")
            print(f"   Optimal lag: {optimal_lag} days (corr: {cross_corr[optimal_lag]:.4f})")
            if optimal_lag < 0:
                print(f"   🟢 DOGE leads by {abs(optimal_lag)} days")
            elif optimal_lag > 0:
                print(f"   🔴 BTC leads by {optimal_lag} days")
            else:
                print(f"   ⚖️  Simultaneous movement")
        
        return regime_results
    
    def find_specific_periods(self):
        """Identify specific time periods for focused analysis"""
        print("\n📅 Identifying specific high-impact periods...")
        
        periods = {
            # Major crypto events
            'covid_crash': ('2020-03-01', '2020-04-30'),
            'tesla_announcement': ('2021-01-01', '2021-03-31'),
            'musk_doge_tweets': ('2021-04-01', '2021-06-30'),
            'crypto_winter': ('2022-05-01', '2022-08-31'),
            'ftx_collapse': ('2022-11-01', '2022-12-31'),
            'recent_bull': ('2024-10-01', '2025-01-31')
        }
        
        period_results = {}
        
        for period_name, (start, end) in periods.items():
            try:
                period_data = self.data[start:end]
                if len(period_data) < 5:
                    continue
                
                # Calculate correlation for this period
                corr = pearsonr(period_data['doge_ret'], period_data['btc_ret'])[0]
                
                # Cross-correlation
                cross_corr = {}
                for lag in [-2, -1, 0, 1, 2]:
                    if abs(lag) < len(period_data):
                        if lag < 0:
                            cc = pearsonr(period_data['doge_ret'][:-abs(lag)], 
                                         period_data['btc_ret'][abs(lag):])[0]
                        elif lag > 0:
                            cc = pearsonr(period_data['doge_ret'][lag:], 
                                         period_data['btc_ret'][:-lag])[0]
                        else:
                            cc = corr
                        cross_corr[lag] = cc
                
                optimal_lag = max(cross_corr.keys(), key=lambda k: abs(cross_corr[k]))
                
                period_results[period_name] = {
                    'period': (start, end),
                    'correlation': corr,
                    'optimal_lag': optimal_lag,
                    'max_cross_corr': cross_corr[optimal_lag],
                    'days': len(period_data),
                    'avg_doge_ret': period_data['doge_ret'].mean(),
                    'avg_btc_ret': period_data['btc_ret'].mean()
                }
                
                print(f"\n🗓️  {period_name.upper()} ({start} to {end}):")
                print(f"   Days: {len(period_data)}")
                print(f"   Correlation: {corr:.4f}")
                print(f"   Optimal lag: {optimal_lag} ({'DOGE leads' if optimal_lag < 0 else 'BTC leads' if optimal_lag > 0 else 'Simultaneous'})")
                print(f"   Avg DOGE return: {period_data['doge_ret'].mean()*100:.2f}%")
                print(f"   Avg BTC return: {period_data['btc_ret'].mean()*100:.2f}%")
                
            except Exception as e:
                print(f"⚠️  Could not analyze {period_name}: {e}")
        
        return period_results
    
    def visualize_focused_analysis(self, regime_results, period_results):
        """Create improved market condition/correlation matrix visualization"""
        print("\n📊 Creating improved market condition/correlation matrix visualization...")

        # Prepare correlation matrix for regimes
        regime_names = list(regime_results.keys())
        regime_corrs = [regime_results[r]['correlation'] for r in regime_names]
        regime_lags = [regime_results[r]['optimal_lag'] for r in regime_names]

        # Matrix: regime x (correlation, optimal lag)
        matrix_data = np.array([
            [regime_results[r]['correlation'], regime_results[r]['optimal_lag']] for r in regime_names
        ])

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle('DOGE-BTC: Market Condition Correlation Matrix', fontsize=16, fontweight='bold')

        # 1. Correlation by regime (bar chart)
        ax1 = axes[0]
        colors = ['green' if lag < 0 else 'red' if lag > 0 else 'blue' for lag in regime_lags]
        bars = ax1.bar(regime_names, regime_corrs, color=colors, alpha=0.7)
        ax1.set_title('Correlation by Market Regime')
        ax1.set_ylabel('Correlation')
        ax1.tick_params(axis='x', rotation=45)
        for bar, lag in zip(bars, regime_lags):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'lag: {lag}', ha='center', va='bottom', fontsize=8)

        # 2. Correlation matrix (heatmap)
        ax2 = axes[1]
        sns.heatmap(matrix_data, annot=True, fmt='.2f', cmap='Blues',
                    xticklabels=['Correlation', 'Optimal Lag'], yticklabels=regime_names, ax=ax2, cbar=True)
        ax2.set_title('Market Regime Correlation Matrix')

        plt.tight_layout()
        plt.savefig('event_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def find_breakout_moments(self, threshold=0.15):
        """Find specific breakout moments for detailed analysis"""
        print(f"\n💥 Finding breakout moments (>{threshold*100}% moves)...")
        
        # Find days where either asset moved significantly
        doge_breakouts = self.data[abs(self.data['doge_ret']) > threshold]
        btc_breakouts = self.data[abs(self.data['btc_ret']) > threshold]
        
        breakout_analysis = []
        
        # Analyze DOGE breakouts
        for date, row in doge_breakouts.iterrows():
            # Look at BTC movement in following days
            future_btc = []
            for days_ahead in [1, 2, 3]:
                try:
                    future_date = date + timedelta(days=days_ahead)
                    if future_date in self.data.index:
                        future_btc.append(self.data.loc[future_date, 'btc_ret'])
                except:
                    future_btc.append(0)
            
            breakout_analysis.append({
                'date': date,
                'type': 'DOGE_breakout',
                'initial_move': row['doge_ret'],
                'btc_same_day': row['btc_ret'],
                'btc_next_day': future_btc[0] if future_btc else 0,
                'btc_2_days': future_btc[1] if len(future_btc) > 1 else 0,
                'btc_3_days': future_btc[2] if len(future_btc) > 2 else 0
            })
        
        breakouts_df = pd.DataFrame(breakout_analysis)
        
        if len(breakouts_df) > 0:
            # Calculate correlations between DOGE breakouts and future BTC moves
            print(f"\n📈 DOGE BREAKOUT ANALYSIS ({len(breakouts_df)} events):")
            print(f"   Same day BTC correlation: {pearsonr(breakouts_df['initial_move'], breakouts_df['btc_same_day'])[0]:.4f}")
            print(f"   Next day BTC correlation: {pearsonr(breakouts_df['initial_move'], breakouts_df['btc_next_day'])[0]:.4f}")
            print(f"   2-day BTC correlation: {pearsonr(breakouts_df['initial_move'], breakouts_df['btc_2_days'])[0]:.4f}")
            print(f"   3-day BTC correlation: {pearsonr(breakouts_df['initial_move'], breakouts_df['btc_3_days'])[0]:.4f}")
        
        return breakouts_df
    
    def create_summary_dashboard(self, regime_results, period_results, breakouts_df):
        """Create a comprehensive summary dashboard"""
        print("\n📋 FOCUSED ANALYSIS SUMMARY")
        print("=" * 50)
        
        # Find strongest leading relationships
        strongest_leading = {}
        for regime, results in regime_results.items():
            if results['optimal_lag'] < 0:  # DOGE leads
                strongest_leading[regime] = {
                    'lag': abs(results['optimal_lag']),
                    'correlation': results['max_cross_corr'],
                    'days': results['days']
                }
        
        print(f"\n🎯 STRONGEST DOGE LEADING SIGNALS:")
        if strongest_leading:
            for regime, data in sorted(strongest_leading.items(), 
                                     key=lambda x: x[1]['correlation'], reverse=True):
                print(f"   📈 {regime}: {data['lag']} days ahead (corr: {data['correlation']:.4f}, n={data['days']})")
        else:
            print("   ❌ No strong leading relationships found in any regime")
        
        print(f"\n📊 CORRELATION BY MARKET CONDITIONS:")
        regime_corrs = [(r, res['correlation']) for r, res in regime_results.items()]
        regime_corrs.sort(key=lambda x: x[1], reverse=True)
        
        for regime, corr in regime_corrs:
            strength = "🟢 Strong" if corr > 0.6 else "🟡 Moderate" if corr > 0.3 else "🔴 Weak"
            print(f"   {strength}: {regime} ({corr:.4f})")
        
        print(f"\n💥 BREAKOUT ANALYSIS:")
        if len(breakouts_df) > 0:
            next_day_corr = pearsonr(breakouts_df['initial_move'], breakouts_df['btc_next_day'])[0]
            print(f"   DOGE breakouts → BTC next day: {next_day_corr:.4f}")
            if abs(next_day_corr) > 0.3:
                print(f"   🟢 Moderate predictive signal detected!")
            else:
                print(f"   🟡 Limited predictive power")
        
        print(f"\n💡 KEY INSIGHTS:")
        
        # Overall conclusion
        has_leading = any(res['optimal_lag'] < 0 and abs(res['max_cross_corr']) > 0.4 
                         for res in regime_results.values())
        
        if has_leading:
            print(f"   ✅ DOGE shows leading indicator potential in specific market conditions")
            print(f"   🎯 Focus on high volatility and bull run periods for best signals")
        else:
            print(f"   ⚠️  DOGE does not consistently lead BTC across market regimes")
            print(f"   📊 Relationship is primarily simultaneous/reactive")
        
        # Actionable recommendations
        print(f"\n🚀 ACTIONABLE RECOMMENDATIONS:")
        print(f"   1. Monitor DOGE during high volatility periods (correlation varies widely)")
        print(f"   2. Look for regime-specific patterns rather than overall correlation")
        print(f"   3. Focus on major market events and bull runs for strongest signals")
        if strongest_leading:
            best_regime = max(strongest_leading.keys(), 
                            key=lambda x: strongest_leading[x]['correlation'])
            print(f"   4. Best leading signal in {best_regime} conditions")

def run_focused_analysis():
    """Run the complete focused analysis"""
    analyzer = EventFocusedAnalyzer()
    
    # Run regime analysis
    regime_results = analyzer.analyze_regime_correlations()
    
    # Run period-specific analysis
    period_results = analyzer.find_specific_periods()
    
    # Find breakout moments
    breakouts_df = analyzer.find_breakout_moments()
    
    # Create visualizations
    analyzer.visualize_focused_analysis(regime_results, period_results)
    
    # Generate summary
    analyzer.create_summary_dashboard(regime_results, period_results, breakouts_df)
    
    return analyzer, regime_results, period_results, breakouts_df

if __name__ == "__main__":
    results = run_focused_analysis()