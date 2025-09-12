import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

def quick_analysis(doge_file='datasets/doge_yf.csv', btc_file='datasets/btc_yf.csv'):
    """Quick 5-minute analysis of DOGE-BTC relationship"""
    
    print("🚀 Quick DOGE-BTC Analysis")
    print("-" * 30)
    
    # Load and prepare data
    doge = pd.read_csv(doge_file, parse_dates=['Date'], index_col='Date')
    btc = pd.read_csv(btc_file, parse_dates=['Date'], index_col='Date')
    
    # Get close prices (handle different column formats)
    doge_price = doge['Close'] if 'Close' in doge.columns else doge.iloc[:, -2]
    btc_price = btc['Close'] if 'Close' in btc.columns else btc.iloc[:, -2]
    
    # Merge and calculate returns
    data = pd.DataFrame({
        'doge': doge_price,
        'btc': btc_price
    }).dropna()

    # Convert to numeric
    data['doge'] = pd.to_numeric(data['doge'], errors='coerce')
    data['btc'] = pd.to_numeric(data['btc'], errors='coerce')
    data = data.dropna(subset=['doge', 'btc'])

    data['doge_ret'] = data['doge'].pct_change()
    data['btc_ret'] = data['btc'].pct_change()
    data.dropna(inplace=True)
    
    # Basic stats
    print(f"📅 Period: {data.index[0].date()} to {data.index[-1].date()}")
    print(f"📊 Days: {len(data):,}")
    
    # Correlations
    price_corr = pearsonr(data['doge'], data['btc'])[0]
    returns_corr = pearsonr(data['doge_ret'], data['btc_ret'])[0]
    
    print(f"\n🔗 CORRELATIONS:")
    print(f"   Price: {price_corr:.4f}")
    print(f"   Returns: {returns_corr:.4f}")
    
    # Rolling correlations
    data['corr_30d'] = data['doge_ret'].rolling(30).corr(data['btc_ret'])
    data['corr_90d'] = data['doge_ret'].rolling(90).corr(data['btc_ret'])
    
    print(f"   30d avg: {data['corr_30d'].mean():.4f}")
    print(f"   90d avg: {data['corr_90d'].mean():.4f}")
    
    # Cross-correlation (leading indicator test)
    lags = [-5, -3, -1, 0, 1, 3, 5]
    max_corr = -1
    best_lag = 0
    
    print(f"\n🎯 CROSS-CORRELATION:")
    for lag in lags:
        if lag < 0:
            corr = pearsonr(data['doge_ret'][:-abs(lag)], data['btc_ret'][abs(lag):])[0]
        elif lag > 0:
            corr = pearsonr(data['doge_ret'][lag:], data['btc_ret'][:-lag])[0]
        else:
            corr = returns_corr
        
        print(f"   Lag {lag:2d}: {corr:.4f}" + (" 🎯" if abs(corr) > abs(max_corr) else ""))
        
        if abs(corr) > abs(max_corr):
            max_corr = corr
            best_lag = lag
    
    print(f"\n📈 RESULT:")
    if best_lag < 0:
        print(f"   ✅ DOGE LEADS BTC by {abs(best_lag)} days (corr: {max_corr:.4f})")
    elif best_lag > 0:
        print(f"   ❌ BTC LEADS DOGE by {best_lag} days (corr: {max_corr:.4f})")
    else:
        print(f"   ⚖️  Simultaneous movement (corr: {max_corr:.4f})")
    
    # Quick visualization
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Normalized prices
    norm_doge = data['doge'] / data['doge'].iloc[0]
    norm_btc = data['btc'] / data['btc'].iloc[0]
    
    axes[0,0].plot(norm_doge, label='DOGE', alpha=0.8)
    axes[0,0].plot(norm_btc, label='BTC', alpha=0.8)
    axes[0,0].set_title('Normalized Prices')
    axes[0,0].set_yscale('log')
    axes[0,0].legend()
    
    # Rolling correlation
    axes[0,1].plot(data['corr_30d'], label='30d correlation')
    axes[0,1].axhline(y=0.5, color='red', linestyle='--', alpha=0.5)
    axes[0,1].set_title('30-Day Rolling Correlation')
    axes[0,1].set_ylim(-1, 1)
    axes[0,1].legend()
    
    # Cross-correlation
    corrs = []
    for lag in range(-10, 11):
        if lag < 0:
            corr = pearsonr(data['doge_ret'][:-abs(lag)], data['btc_ret'][abs(lag):])[0]
        elif lag > 0:
            corr = pearsonr(data['doge_ret'][lag:], data['btc_ret'][:-lag])[0]
        else:
            corr = returns_corr
        corrs.append(corr)
    
    axes[1,0].plot(range(-10, 11), corrs, marker='o')
    axes[1,0].axvline(x=0, color='red', linestyle='--', alpha=0.5)
    axes[1,0].axvline(x=best_lag, color='green', linestyle='--', alpha=0.7)
    axes[1,0].set_title('Cross-Correlation')
    axes[1,0].set_xlabel('Lag (negative = DOGE leads)')
    axes[1,0].grid(True, alpha=0.3)
    
    # Returns scatter
    axes[1,1].scatter(data['doge_ret'], data['btc_ret'], alpha=0.5, s=1)
    axes[1,1].set_xlabel('DOGE Returns')
    axes[1,1].set_ylabel('BTC Returns')
    axes[1,1].set_title('Returns Scatter')
    
    plt.tight_layout()
    plt.savefig('doge_btc_analysis.png')
    plt.show()
    
    return data, best_lag, max_corr

# Run quick analysis
if __name__ == "__main__":
    data, lag, corr = quick_analysis()