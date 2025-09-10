import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta

# Load data
btc = pd.read_csv('btc_binance_hourly.csv', parse_dates=['Date'])
doge = pd.read_csv('doge_binance_hourly.csv', parse_dates=['Date'])
events = pd.read_csv('events.csv')
events['timestamp_utc'] = pd.to_datetime(events['timestamp_utc'], errors='coerce')
events = events.dropna(subset=['timestamp_utc'])

# Merge and clean
btc_clean = btc[['Date', 'Close']].rename(columns={'Close': 'BTC_Close'})
doge_clean = doge[['Date', 'Close']].rename(columns={'Close': 'DOGE_Close'})
df = pd.merge(btc_clean, doge_clean, on='Date', how='inner').sort_values('Date')
df['BTC_Close'] = pd.to_numeric(df['BTC_Close'], errors='coerce')
df['DOGE_Close'] = pd.to_numeric(df['DOGE_Close'], errors='coerce')
df = df.dropna()
df['BTC_ret_hourly'] = df['BTC_Close'].pct_change()
df['DOGE_ret_hourly'] = df['DOGE_Close'].pct_change()
df = df.dropna()

# Rolling cross-correlation and lag
window_hours = 24 * 7  # 7 days
step_hours = 6
results = []
for i in range(window_hours, len(df), step_hours):
    window = df.iloc[i-window_hours:i]
    x = window['BTC_ret_hourly'].values
    y = window['DOGE_ret_hourly'].values
    n = len(x)
    x = (x - np.mean(x)) / np.std(x)
    y = (y - np.mean(y)) / np.std(y)
    ccf = np.correlate(x, y, mode='full') / n
    lags = np.arange(-n+1, n)
    max_idx = np.argmax(np.abs(ccf))
    optimal_lag = lags[max_idx]
    max_ccf = ccf[max_idx]
    corr = np.corrcoef(window['BTC_ret_hourly'], window['DOGE_ret_hourly'])[0,1]
    results.append({
        'date': window['Date'].iloc[-1],
        'pearson_hourly': corr,
        'optimal_lag_hours': optimal_lag,
        'ccf_max': max_ccf
    })
rolling = pd.DataFrame(results)

# Plot lead/lag and overlay events
plt.figure(figsize=(14,6))
plt.plot(rolling['date'], rolling['optimal_lag_hours'], label='Optimal Lag (hours)')
for _, event in events.iterrows():
    plt.axvline(event['timestamp_utc'], color='red', linestyle='--', alpha=0.5)
plt.title('BTC-DOGE Lead/Lag (Optimal Lag) with Event Overlays')
plt.ylabel('Lag (hours) (Negative=BTC leads, Positive=DOGE leads)')
plt.legend()
plt.tight_layout()
plt.savefig('lead_lag_with_events.png')
plt.show()

plt.figure(figsize=(14,6))
plt.plot(rolling['date'], rolling['pearson_hourly'], label='Hourly Correlation')
for _, event in events.iterrows():
    plt.axvline(event['timestamp_utc'], color='purple', linestyle='--', alpha=0.5)
plt.title('BTC-DOGE Hourly Correlation with Event Overlays')
plt.ylabel('Correlation')
plt.legend()
plt.tight_layout()
plt.savefig('correlation_with_events.png')
plt.show()

# Event impact summary
print("\nEvent Impact Analysis (±3 days around each event):")
for _, event in events.iterrows():
    event_time = event['timestamp_utc']
    mask = (rolling['date'] >= event_time - timedelta(days=3)) & (rolling['date'] <= event_time + timedelta(days=3))
    window = rolling[mask]
    if len(window) > 0:
        print(f"\nEvent: {event['title']} ({event_time.date()})")
        print(f"Mean correlation: {window['pearson_hourly'].mean():.3f}")
        print(f"Mean optimal lag: {window['optimal_lag_hours'].mean():.2f} hours")
        print(f"Lag std: {window['optimal_lag_hours'].std():.2f} hours")
        print(f"Correlation std: {window['pearson_hourly'].std():.3f}")
    else:
        print(f"\nEvent: {event['title']} ({event_time.date()}) - No data in window.")

print("\nCheck the plots for visual alignment of events with changes in lead/lag and correlation.")
