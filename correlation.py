import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load data from datasets folder
btc = pd.read_csv('datasets/btc_yf.csv', parse_dates=['Date'])
doge = pd.read_csv('datasets/doge_yf.csv', parse_dates=['Date'])

# Ensure both have 'Date' and 'Close' columns
btc = btc[['Date', 'Close']].rename(columns={'Close': 'BTC_Close'})
doge = doge[['Date', 'Close']].rename(columns={'Close': 'DOGE_Close'})

# Convert Close columns to numeric, coerce errors to NaN
btc['BTC_Close'] = pd.to_numeric(btc['BTC_Close'], errors='coerce')
doge['DOGE_Close'] = pd.to_numeric(doge['DOGE_Close'], errors='coerce')

# Merge on Date
df = pd.merge(btc, doge, on='Date', how='inner').sort_values('Date')

# Drop rows with missing Close values
df = df.dropna(subset=['BTC_Close', 'DOGE_Close'])

# Calculate daily returns
df['BTC_Return'] = df['BTC_Close'].pct_change()
df['DOGE_Return'] = df['DOGE_Close'].pct_change()

# Drop first row (NaN returns)
df = df.dropna()

# Correlation analysis
corr = df[['BTC_Return', 'DOGE_Return']].corr().iloc[0,1]
print(f"Pearson correlation (daily returns): {corr:.4f}")

# Rolling correlation (30-day window)
df['RollingCorr'] = df['BTC_Return'].rolling(30).corr(df['DOGE_Return'])
plt.figure(figsize=(10,4))
plt.plot(df['Date'], df['RollingCorr'])
plt.title('30-day Rolling Correlation (BTC vs DOGE Returns)')
plt.xlabel('Date')
plt.ylabel('Correlation')
plt.tight_layout()
plt.savefig('rolling_correlation.png')
plt.close()

# Cross-correlation (leading/lagging)
def cross_corr(x, y, max_lag=30):
    lags = range(-max_lag, max_lag+1)
    corr = [x.corr(y.shift(lag)) for lag in lags]
    return lags, corr

lags, corrs = cross_corr(df['BTC_Return'], df['DOGE_Return'])
plt.figure(figsize=(8,4))
plt.plot(lags, corrs)
plt.title('Cross-correlation: BTC vs DOGE Returns')
plt.xlabel('Lag (days)')
plt.ylabel('Correlation')
plt.axvline(0, color='k', linestyle='--')
plt.tight_layout()
plt.savefig('cross_correlation.png')
plt.close()

max_corr_idx = np.argmax(np.abs(corrs))
print(f"Max cross-correlation at lag {lags[max_corr_idx]} days: {corrs[max_corr_idx]:.4f}")

# Interpretation
if lags[max_corr_idx] > 0:
    print("BTC returns lead DOGE returns.")
elif lags[max_corr_idx] < 0:
    print("DOGE returns lead BTC returns.")
else:
    print("No clear lead/lag relationship.")

lead_lag_text = ""
if lags[max_corr_idx] > 0:
    lead_lag_text = "BTC returns lead DOGE returns."
elif lags[max_corr_idx] < 0:
    lead_lag_text = "DOGE returns lead BTC returns."
else:
    lead_lag_text = "No clear lead/lag relationship."

# Save results
df.to_csv('btc_doge_merged.csv', index=False)

# Save Markdown report
with open('correlation_report.md', 'w') as f:
    f.write(f"# BTC vs DOGE Correlation Analysis\n\n")
    f.write(f"## Pearson Correlation (Daily Returns)\n\n")
    f.write(f"**Correlation coefficient:** {corr:.4f}\n\n")
    f.write(f"## Rolling Correlation (30-day window)\n\n")
    f.write(f"![Rolling Correlation](rolling_correlation.png)\n\n")
    f.write(f"## Cross-correlation (Lead/Lag Analysis)\n\n")
    f.write(f"![Cross Correlation](cross_correlation.png)\n\n")
    f.write(f"**Max cross-correlation at lag {lags[max_corr_idx]} days:** {corrs[max_corr_idx]:.4f}\n\n")
    f.write(f"**Interpretation:** {lead_lag_text}\n\n")