import pandas as pd
import matplotlib.pyplot as plt

# Load data
btc = pd.read_csv('btc_yf.csv', parse_dates=['Date'])
doge = pd.read_csv('doge_yf.csv', parse_dates=['Date'])

# Ensure columns
btc = btc[['Date', 'Close']].rename(columns={'Close': 'BTC_Close'})
doge = doge[['Date', 'Close']].rename(columns={'Close': 'DOGE_Close'})

# Merge
df = pd.merge(btc, doge, on='Date', how='inner').sort_values('Date')

# Convert to numeric
df['BTC_Close'] = pd.to_numeric(df['BTC_Close'], errors='coerce')
df['DOGE_Close'] = pd.to_numeric(df['DOGE_Close'], errors='coerce')
df = df.dropna(subset=['BTC_Close', 'DOGE_Close'])

# Define time windows
windows = [
    ("2019-01-01", "2020-12-31", "Pre-meme cycle (2019-2020)"),
    ("2021-01-01", "2021-12-31", "Meme season (2021)") ,
    ("2022-01-01", "2023-12-31", "Crypto winter (2022-2023)"),
    ("2024-01-01", "2025-09-01", "ETF & meme rallies (2024-2025)")
]

corrs = []
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for i, (start, end, label) in enumerate(windows):
    period = df[(df['Date'] >= start) & (df['Date'] <= end)].copy()
    if len(period) < 2:
        corrs.append((label, None))
        axes[i].set_title(f"{label}\nInsufficient data")
        axes[i].axis('off')
        continue
    # Daily returns
    period['BTC_ret'] = period['BTC_Close'].pct_change()
    period['DOGE_ret'] = period['DOGE_Close'].pct_change()
    period = period.dropna()
    corr = period[['BTC_ret', 'DOGE_ret']].corr().iloc[0,1]
    corrs.append((label, corr))
    axes[i].plot(period['Date'], period['BTC_ret'], label='BTC Return', alpha=0.7)
    axes[i].plot(period['Date'], period['DOGE_ret'], label='DOGE Return', alpha=0.7)
    axes[i].set_title(f"{label}\nCorrelation: {corr:.4f}")
    axes[i].legend()
    axes[i].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('correlation_time.png')
plt.show()

print("Correlation coefficients by period:")
for label, corr in corrs:
    print(f"{label}: {corr if corr is not None else 'Insufficient data'}")
