import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import grangercausalitytests, adfuller
from statsmodels.stats.diagnostic import het_white
from statsmodels.regression.linear_model import OLS
import matplotlib.pyplot as plt
import seaborn as sns

class EnhancedGrangerAnalyzer:
    """Enhanced Granger Causality with business intelligence focus"""
    
    def __init__(self):
        self.results = {}
        self.business_insights = {}
    
    def comprehensive_granger_test(self, data, max_lags=10, confidence_levels=[0.01, 0.05, 0.10]):
        """
        Multi-lag, multi-confidence Granger causality with business interpretation
        """
        print("🔬 COMPREHENSIVE GRANGER CAUSALITY ANALYSIS")
        print("="*60)
        
        # Prepare data
        test_data = data[['DOGE_log_return', 'BTC_log_return']].dropna()
        
        # Check stationarity first
        self._check_stationarity(test_data)
        
        # Test both directions with multiple lags
        directions = [
            ('DOGE→BTC', test_data[['BTC_log_return', 'DOGE_log_return']]),
            ('BTC→DOGE', test_data[['DOGE_log_return', 'BTC_log_return']])
        ]
        
        granger_results = {}
        
        for direction_name, direction_data in directions:
            print(f"\n📊 Testing: {direction_name}")
            print("-" * 40)
            
            try:
                # Run Granger test for multiple lags
                gc_results = grangercausalitytests(direction_data, maxlag=max_lags)
                
                # Extract results for each lag
                lag_results = {}
                for lag in range(1, max_lags + 1):
                    if lag in gc_results:
                        # Get different test statistics
                        f_test = gc_results[lag][0]['ssr_ftest']
                        lm_test = gc_results[lag][0]['lrtest']
                        
                        lag_results[lag] = {
                            'f_stat': f_test[0],
                            'f_pvalue': f_test[1],
                            'lm_stat': lm_test[0], 
                            'lm_pvalue': lm_test[1],
                            'sample_size': len(direction_data) - lag
                        }
                        
                        # Business interpretation for each confidence level
                        significance_levels = []
                        for conf in confidence_levels:
                            if f_test[1] < conf:
                                significance_levels.append(f"{(1-conf)*100:.0f}%")
                        
                        sig_text = " & ".join(significance_levels) if significance_levels else "Not significant"
                        
                        print(f"  Lag {lag:2d}: F-stat={f_test[0]:6.3f}, p-value={f_test[1]:.4f} → {sig_text}")
                
                granger_results[direction_name] = lag_results
                
                # Find optimal lag (lowest p-value)
                best_lag = min(lag_results.keys(), key=lambda k: lag_results[k]['f_pvalue'])
                best_pvalue = lag_results[best_lag]['f_pvalue']
                
                print(f"\n  🎯 BEST LAG: {best_lag} periods (p-value: {best_pvalue:.4f})")
                
                # Business interpretation
                if best_pvalue < 0.01:
                    strength = "VERY STRONG"
                    business_action = "High confidence trading signal"
                elif best_pvalue < 0.05:
                    strength = "STRONG" 
                    business_action = "Reliable predictive relationship"
                elif best_pvalue < 0.10:
                    strength = "MODERATE"
                    business_action = "Weak signal, use with caution"
                else:
                    strength = "WEAK/NONE"
                    business_action = "No actionable predictive power"
                
                print(f"  💡 STRENGTH: {strength}")
                print(f"  💼 BUSINESS ACTION: {business_action}")
                
            except Exception as e:
                print(f"  ❌ Error in {direction_name} test: {e}")
                granger_results[direction_name] = {}
        
        self.results['granger_comprehensive'] = granger_results
        return granger_results
    
    def _check_stationarity(self, data):
        """Check and report stationarity for business context"""
        print("\n🔍 STATIONARITY CHECK (Required for Valid Results)")
        print("-" * 50)
        
        for col in data.columns:
            adf_stat, adf_pvalue = adfuller(data[col].dropna())[0:2]
            
            if adf_pvalue < 0.05:
                status = "✅ STATIONARY"
                interpretation = "Valid for Granger testing"
            else:
                status = "⚠️  NON-STATIONARY" 
                interpretation = "Results may be unreliable"
            
            print(f"{col:15s}: {status} (p-value: {adf_pvalue:.4f}) → {interpretation}")
    
    def regime_specific_granger(self, data, regime_column='market_regime'):
        """
        Granger causality by market regime - KEY BUSINESS INSIGHT
        """
        print(f"\n🎯 REGIME-SPECIFIC GRANGER CAUSALITY")
        print("="*60)
        print("This reveals when DOGE→BTC vs BTC→DOGE relationships are strongest")
        
        regime_granger = {}
        
        for regime in data[regime_column].unique():
            if pd.isna(regime):
                continue
                
            regime_data = data[data[regime_column] == regime]
            
            if len(regime_data) < 50:  # Need sufficient data
                print(f"\n⚠️  {regime}: Insufficient data ({len(regime_data)} obs)")
                continue
            
            print(f"\n📈 REGIME: {regime} ({len(regime_data)} observations)")
            print("-" * 40)
            
            # Test both directions for this regime
            test_data = regime_data[['DOGE_log_return', 'BTC_log_return']].dropna()
            
            if len(test_data) < 30:
                print(f"   ⚠️  Still insufficient after cleaning ({len(test_data)} obs)")
                continue
            
            max_lags = min(5, len(test_data) // 10)  # Conservative lag selection
            
            regime_results = {}
            
            # DOGE → BTC test
            try:
                doge_btc_test = grangercausalitytests(
                    test_data[['BTC_log_return', 'DOGE_log_return']], 
                    maxlag=max_lags
                )
                
                # Find best lag for DOGE→BTC
                best_lag_doge = min(range(1, max_lags+1), 
                                  key=lambda k: doge_btc_test[k][0]['ssr_ftest'][1] if k in doge_btc_test else 1.0)
                
                regime_results['DOGE→BTC'] = {
                    'best_lag': best_lag_doge,
                    'p_value': doge_btc_test[best_lag_doge][0]['ssr_ftest'][1],
                    'f_stat': doge_btc_test[best_lag_doge][0]['ssr_ftest'][0]
                }
                
            except Exception as e:
                regime_results['DOGE→BTC'] = {'error': str(e)}
            
            # BTC → DOGE test  
            try:
                btc_doge_test = grangercausalitytests(
                    test_data[['DOGE_log_return', 'BTC_log_return']], 
                    maxlag=max_lags
                )
                
                # Find best lag for BTC→DOGE
                best_lag_btc = min(range(1, max_lags+1),
                                 key=lambda k: btc_doge_test[k][0]['ssr_ftest'][1] if k in btc_doge_test else 1.0)
                
                regime_results['BTC→DOGE'] = {
                    'best_lag': best_lag_btc,
                    'p_value': btc_doge_test[best_lag_btc][0]['ssr_ftest'][1],
                    'f_stat': btc_doge_test[best_lag_btc][0]['ssr_ftest'][0]
                }
                
            except Exception as e:
                regime_results['BTC→DOGE'] = {'error': str(e)}
            
            # Business interpretation for this regime
            print("   Results:")
            for direction, results in regime_results.items():
                if 'error' not in results:
                    p_val = results['p_value']
                    lag = results['best_lag']
                    
                    if p_val < 0.05:
                        significance = "✅ SIGNIFICANT"
                        action = "ACTIONABLE"
                    elif p_val < 0.10:
                        significance = "⚠️  WEAK"
                        action = "MONITOR"
                    else:
                        significance = "❌ NOT SIGNIFICANT"
                        action = "IGNORE"
                    
                    print(f"   {direction:8s}: {significance} (lag={lag}, p={p_val:.3f}) → {action}")
                else:
                    print(f"   {direction:8s}: ERROR - {results['error']}")
            
            regime_granger[regime] = regime_results
        
        # BUSINESS SUMMARY
        print(f"\n💼 BUSINESS STRATEGY BY REGIME:")
        print("-" * 40)
        
        for regime, results in regime_granger.items():
            doge_p = results.get('DOGE→BTC', {}).get('p_value', 1.0)
            btc_p = results.get('BTC→DOGE', {}).get('p_value', 1.0)
            
            if doge_p < 0.05 and btc_p < 0.05:
                strategy = "BIDIRECTIONAL - Use both as signals"
            elif doge_p < 0.05:
                strategy = "DOGE LEADS - Use DOGE to predict BTC"
            elif btc_p < 0.05:
                strategy = "BTC LEADS - Use BTC to predict DOGE"
            else:
                strategy = "NO CLEAR LEADER - Focus on correlation"
            
            print(f"{regime:20s}: {strategy}")
        
        self.results['regime_granger'] = regime_granger
        return regime_granger
    
    def rolling_granger_analysis(self, data, window_size=252, step_size=21):
        """
        Rolling window Granger causality - detects relationship changes over time
        """
        print(f"\n📊 ROLLING GRANGER CAUSALITY ANALYSIS")
        print("="*60)
        print(f"Window: {window_size} days, Step: {step_size} days")
        
        test_data = data[['Date', 'DOGE_log_return', 'BTC_log_return']].dropna()
        
        rolling_results = []
        
        for i in range(0, len(test_data) - window_size, step_size):
            window_data = test_data.iloc[i:i+window_size]
            window_date = window_data['Date'].iloc[-1]  # End date of window
            
            try:
                # Test DOGE → BTC
                doge_btc_test = grangercausalitytests(
                    window_data[['BTC_log_return', 'DOGE_log_return']], 
                    maxlag=3  # Conservative for rolling windows
                )
                
                doge_p = doge_btc_test[1][0]['ssr_ftest'][1]  # Use lag=1 for consistency
                
                # Test BTC → DOGE
                btc_doge_test = grangercausalitytests(
                    window_data[['DOGE_log_return', 'BTC_log_return']], 
                    maxlag=3
                )
                
                btc_p = btc_doge_test[1][0]['ssr_ftest'][1]
                
                rolling_results.append({
                    'date': window_date,
                    'doge_leads_pvalue': doge_p,
                    'btc_leads_pvalue': btc_p,
                    'doge_significant': doge_p < 0.05,
                    'btc_significant': btc_p < 0.05
                })
                
            except Exception as e:
                # Skip problematic windows
                continue
        
        rolling_df = pd.DataFrame(rolling_results)
        
        if len(rolling_df) > 0:
            # Calculate summary statistics
            doge_significant_pct = (rolling_df['doge_significant'].sum() / len(rolling_df)) * 100
            btc_significant_pct = (rolling_df['btc_significant'].sum() / len(rolling_df)) * 100
            
            print(f"\n📈 ROLLING WINDOW RESULTS:")
            print(f"DOGE leads BTC: {doge_significant_pct:.1f}% of time periods")
            print(f"BTC leads DOGE: {btc_significant_pct:.1f}% of time periods")
            
            # Business interpretation
            if doge_significant_pct > btc_significant_pct + 20:
                dominant_pattern = "DOGE consistently leads BTC"
                strategy = "Build DOGE-first trading signals"
            elif btc_significant_pct > doge_significant_pct + 20:
                dominant_pattern = "BTC consistently leads DOGE"
                strategy = "Build BTC-first trading signals"
            else:
                dominant_pattern = "Leadership alternates"
                strategy = "Use regime-adaptive strategy"
            
            print(f"\n💡 DOMINANT PATTERN: {dominant_pattern}")
            print(f"💼 RECOMMENDED STRATEGY: {strategy}")
            
            self.results['rolling_granger'] = rolling_df
            
            # Plot rolling results
            self._plot_rolling_granger(rolling_df)
        
        return rolling_df
    
    def _plot_rolling_granger(self, rolling_df):
        """Plot rolling Granger causality results"""
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
        
        # Plot 1: P-values over time
        ax1.plot(rolling_df['date'], rolling_df['doge_leads_pvalue'], 
                'blue', label='DOGE→BTC p-value', linewidth=2)
        ax1.plot(rolling_df['date'], rolling_df['btc_leads_pvalue'], 
                'orange', label='BTC→DOGE p-value', linewidth=2)
        ax1.axhline(y=0.05, color='red', linestyle='--', alpha=0.7, label='5% significance')
        ax1.set_ylabel('P-value (lower = stronger causality)')
        ax1.set_title('Rolling Granger Causality P-values Over Time')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_yscale('log')  # Log scale for p-values
        
        # Plot 2: Significance periods
        ax2.fill_between(rolling_df['date'], 0, 1, 
                        where=rolling_df['doge_significant'], 
                        alpha=0.7, color='blue', label='DOGE leads')
        ax2.fill_between(rolling_df['date'], 0, 1, 
                        where=rolling_df['btc_significant'], 
                        alpha=0.7, color='orange', label='BTC leads')
        ax2.set_ylabel('Significant Leadership')
        ax2.set_title('Periods of Significant Granger Causality')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('rolling_granger_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_granger_business_report(self):
        """Generate executive summary of Granger causality findings"""
        
        print("\n" + "="*70)
        print("📋 GRANGER CAUSALITY: EXECUTIVE BUSINESS REPORT")
        print("="*70)
        
        # Overall findings
        if 'granger_comprehensive' in self.results:
            comp_results = self.results['granger_comprehensive']
            
            print("\n🎯 OVERALL PREDICTIVE RELATIONSHIPS:")
            
            for direction, lag_results in comp_results.items():
                if lag_results:
                    best_lag = min(lag_results.keys(), key=lambda k: lag_results[k]['f_pvalue'])
                    best_p = lag_results[best_lag]['f_pvalue']
                    
                    if best_p < 0.01:
                        confidence = "99%+ confidence"
                        business_value = "HIGH - Implement immediately"
                    elif best_p < 0.05:
                        confidence = "95%+ confidence"
                        business_value = "MEDIUM - Strong signal"
                    elif best_p < 0.10:
                        confidence = "90%+ confidence"
                        business_value = "LOW - Weak signal"
                    else:
                        confidence = "No statistical significance"
                        business_value = "NONE - Do not trade on this"
                    
                    print(f"{direction:10s}: {confidence} (lag={best_lag}) → {business_value}")
        
        # Regime-specific insights
        if 'regime_granger' in self.results:
            print(f"\n📊 REGIME-SPECIFIC TRADING STRATEGIES:")
            
            regime_results = self.results['regime_granger']
            for regime, results in regime_results.items():
                print(f"\n{regime.upper()}:")
                
                doge_p = results.get('DOGE→BTC', {}).get('p_value', 1.0)
                btc_p = results.get('BTC→DOGE', {}).get('p_value', 1.0)
                
                if doge_p < 0.05:
                    print(f"  ✅ Use DOGE signals to predict BTC moves")
                if btc_p < 0.05:
                    print(f"  ✅ Use BTC signals to predict DOGE moves")
                if doge_p >= 0.05 and btc_p >= 0.05:
                    print(f"  ❌ No reliable predictive relationship - avoid directional bets")
        
        # Time stability
        if 'rolling_granger' in self.results:
            rolling_data = self.results['rolling_granger']
            
            doge_stable = (rolling_data['doge_significant'].sum() / len(rolling_data)) * 100
            btc_stable = (rolling_data['btc_significant'].sum() / len(rolling_data)) * 100
            
            print(f"\n⏰ RELATIONSHIP STABILITY OVER TIME:")
            print(f"DOGE→BTC predictive: {doge_stable:.1f}% of time periods")
            print(f"BTC→DOGE predictive: {btc_stable:.1f}% of time periods")
            
            if max(doge_stable, btc_stable) > 60:
                print(f"🎯 STABLE RELATIONSHIP - Suitable for systematic trading")
            else:
                print(f"⚠️  UNSTABLE RELATIONSHIP - Use dynamic/adaptive strategies")
        
        # Investment recommendations
        print(f"\n💼 INVESTMENT COMMITTEE RECOMMENDATIONS:")
        print(f"1. Statistical Rigor: Granger causality provides robust causal evidence")
        print(f"2. Implementation: Use significant relationships for signal generation")
        print(f"3. Risk Management: Monitor relationship stability over time")
        print(f"4. Portfolio Impact: Incorporate into systematic trading strategies")
        
        return self.results

def run_enhanced_granger_analysis(merged_data):
    """
    Run comprehensive Granger causality analysis
    """
    print("\n==== DATA PREVIEW ====")
    print(merged_data.head())
    print("\nColumns:", merged_data.columns.tolist())
    print("Shape:", merged_data.shape)
    print("NaN counts:\n", merged_data.isna().sum())

    analyzer = EnhancedGrangerAnalyzer()

    # 1. Comprehensive multi-lag Granger test
    print("\n🚀 Starting Enhanced Granger Causality Analysis...")
    analyzer.comprehensive_granger_test(merged_data, max_lags=8)

    # 2. Regime-specific analysis (if regime data available)
    if 'market_regime' in merged_data.columns:
        analyzer.regime_specific_granger(merged_data, 'market_regime')

    if 'investor_regime' in merged_data.columns:
        analyzer.regime_specific_granger(merged_data, 'investor_regime')

    # 3. Rolling window analysis
    analyzer.rolling_granger_analysis(merged_data, window_size=180, step_size=30)

    # 4. Generate business report
    analyzer.generate_granger_business_report()

    return analyzer


# MAIN BLOCK FOR DIRECT EXECUTION
if __name__ == "__main__":
    import os
    import sys
    try:
        # Try to find the merged dataset
        dataset_path = os.path.join("datasets", "btc_doge_merged.csv")
        if not os.path.exists(dataset_path):
            print(f"❌ Dataset not found at {dataset_path}")
            sys.exit(1)
        print(f"Loading dataset: {dataset_path}")
        df = pd.read_csv(dataset_path, parse_dates=["Date"])
        # Check for required columns
        required_cols = ["DOGE_log_return", "BTC_log_return"]
        if not all(col in df.columns for col in required_cols):
            # Try to compute log returns from available price columns
            price_cols = ["DOGE_Close", "BTC_Close"]
            if all(col in df.columns for col in price_cols):
                print("Computing log returns from DOGE_Close and BTC_Close columns...")
                df["DOGE_log_return"] = np.log(df["DOGE_Close"]).diff()
                df["BTC_log_return"] = np.log(df["BTC_Close"]).diff()
            else:
                print("❌ Required columns for log returns not found. Columns present:", df.columns.tolist())
                sys.exit(1)
        # Drop rows with NaNs in log returns
        df = df.dropna(subset=["DOGE_log_return", "BTC_log_return"])
        # Run the analysis
        run_enhanced_granger_analysis(df)
    except Exception as e:
        print(f"❌ Error during analysis: {e}")
        import traceback
        traceback.print_exc()