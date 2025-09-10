import pandas as pd
import matplotlib.pyplot as plt

# Load data
btc = pd.read_csv('btc_yf.csv', parse_dates=['Date'])
doge = pd.read_csv('doge_yf.csv', parse_dates=['Date'])

# Merge on Date
df = pd.merge(
    btc[['Date', 'Close']].rename(columns={'Close': 'BTC_Close'}),
    doge[['Date', 'Close']].rename(columns={'Close': 'DOGE_Close'}),
    on='Date', how='inner'
)

# Plot
fig, ax1 = plt.subplots(figsize=(14, 6))

color_btc = 'tab:orange'
color_doge = 'tab:blue'

ax1.set_xlabel('Date')
ax1.set_ylabel('BTC Price (USD)', color=color_btc)
ax1.plot(df['Date'], df['BTC_Close'], color=color_btc, label='BTC Price', linewidth=2)
ax1.tick_params(axis='y', labelcolor=color_btc)

ax2 = ax1.twinx()
ax2.set_ylabel('DOGE Price (USD)', color=color_doge)
ax2.plot(df['Date'], df['DOGE_Close'], color=color_doge, label='DOGE Price', linewidth=2)
ax2.tick_params(axis='y', labelcolor=color_doge)

fig.suptitle('BTC and DOGE Price Series Over Time', fontsize=16, fontweight='bold')
fig.tight_layout(rect=[0, 0.03, 1, 0.95])
fig.savefig('btc_doge_price_series.png', dpi=200)
plt.show()
