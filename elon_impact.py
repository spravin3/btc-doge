import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import grangercausalitytests
import matplotlib.pyplot as plt
import seaborn as sns
import glob
from datetime import timedelta

# --- CONFIG ---
# Paths to data
DOGE_HOURLY_PATH = 'datasets/doge_binance_hourly.csv'
BTC_HOURLY_PATH = 'datasets/btc_binance_hourly.csv'
MUSK_QUOTES_PATH = 'datasets/musk_quote_tweets.csv'
MUSK_ALL_PATH = 'datasets/all_musk_posts.csv'

# --- LOAD DATA ---
def load_hourly_csv(path):
    import csv
    with open(path, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
    if 'timestamp' in header:
        df = pd.read_csv(path, parse_dates=['timestamp'], index_col='timestamp')
    elif 'Date' in header:
        df = pd.read_csv(path, parse_dates=['Date'], index_col='Date')
    else:
        df = pd.read_csv(path, parse_dates=[0], index_col=0)
    # Detect price column
    price_col = next((c for c in df.columns if c.lower() in ['close', 'price']), None)
    if price_col:
        df[price_col] = pd.to_numeric(df[price_col], errors='coerce')
        df['returns'] = df[price_col].pct_change()
    return df

doge_hourly = load_hourly_csv(DOGE_HOURLY_PATH)
btc_hourly = load_hourly_csv(BTC_HOURLY_PATH)

# Remove timezone info from index (make tz-naive)
doge_hourly.index = doge_hourly.index.tz_localize(None) if doge_hourly.index.tz is not None else doge_hourly.index
btc_hourly.index = btc_hourly.index.tz_localize(None) if btc_hourly.index.tz is not None else btc_hourly.index


# --- Load and merge all Musk tweet datasets ---
def load_musk_events():
    dfs = []
    # 1. Quote tweets
    q = pd.read_csv(MUSK_QUOTES_PATH)
    if 'musk_quote_created_at' in q.columns:
        q['event_time'] = pd.to_datetime(q['musk_quote_created_at'], errors='coerce')
        dfs.append(q[['event_time']])
    # 2. All Musk posts
    try:
        a = pd.read_csv(MUSK_ALL_PATH)
        # Try common timestamp columns
        for col in ['created_at', 'timestamp', 'date', 'Datetime', 'Datetime_UTC']:
            if col in a.columns:
                a['event_time'] = pd.to_datetime(a[col], errors='coerce')
                break
        if 'event_time' in a.columns:
            dfs.append(a[['event_time']])
    except Exception as e:
        print(f"Warning: Could not load all_musk_posts.csv: {e}")
    # Merge, dropna, deduplicate
    all_events = pd.concat(dfs, ignore_index=True)
    all_events = all_events.dropna(subset=['event_time'])
    all_events['event_time'] = all_events['event_time'].dt.tz_localize(None)
    all_events = all_events.drop_duplicates(subset=['event_time'])
    return all_events

musk_events = load_musk_events()
print(f"Loaded {len(musk_events)} unique Musk tweet events from all sources.")


# --- A. HOURLY & 5-MIN EVENT IMPACT ANALYSIS ---
window_hours = 12
impact_results_hourly = []
impact_results_5min = []

def load_5min_csv(asset, event_time):
    # Find the closest 5-min file for the event date
    ymd = event_time.strftime('%Y-%m-%d')
    pattern = f"datasets/{asset}usdt_binance_5m_{ymd}.csv"
    files = glob.glob(pattern)
    if not files:
        return None
    path = files[0]
    df = pd.read_csv(path)
    # Try to parse time
    for col in ['timestamp', 'open_time', 'date', 'Date']:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors='coerce')
            df = df.set_index(col)
            break
    price_col = next((c for c in df.columns if c.lower() in ['close', 'price']), None)
    if price_col:
        df[price_col] = pd.to_numeric(df[price_col], errors='coerce')
        df['returns'] = df[price_col].pct_change()
    return df

for _, row in musk_events.iterrows():
    event_time = row['event_time']
    if pd.isnull(event_time):
        continue
    # --- Hourly ---
    window_start = event_time - timedelta(hours=window_hours)
    window_end = event_time + timedelta(hours=window_hours)
    doge_window = doge_hourly.loc[window_start:window_end]['returns']
    btc_window = btc_hourly.loc[window_start:window_end]['returns']
    merged = pd.DataFrame({'doge': doge_window, 'btc': btc_window})
    merged['hours_from_event'] = (merged.index - event_time).total_seconds() / 3600
    merged['event_time'] = event_time
    impact_results_hourly.append(merged)

    # --- 5-min (if 2021 and file exists) ---
    if event_time.year == 2021:
        doge_5m = load_5min_csv('doge', event_time)
        btc_5m = load_5min_csv('btc', event_time)
        if doge_5m is not None and btc_5m is not None:
            window_start_5m = event_time - timedelta(hours=window_hours)
            window_end_5m = event_time + timedelta(hours=window_hours)
            doge_5m_window = doge_5m.loc[window_start_5m:window_end_5m]['returns']
            btc_5m_window = btc_5m.loc[window_start_5m:window_end_5m]['returns']
            merged_5m = pd.DataFrame({'doge': doge_5m_window, 'btc': btc_5m_window})
            merged_5m['hours_from_event'] = (merged_5m.index - event_time).total_seconds() / 3600
            merged_5m['event_time'] = event_time
            impact_results_5min.append(merged_5m)

# Concatenate all windows
impact_df = pd.concat(impact_results_hourly)
avg_impact = impact_df.groupby('hours_from_event')[['doge', 'btc']].mean()

if impact_results_5min:
    impact_df_5m = pd.concat(impact_results_5min)
    avg_impact_5m = impact_df_5m.groupby('hours_from_event')[['doge', 'btc']].mean()
else:
    avg_impact_5m = None


# --- Simplified Visualization ---
plt.figure(figsize=(10,6))
sns.set(style="whitegrid")

def smooth(series, window=7):
    return series.rolling(window, min_periods=1, center=True).mean()

# Focus on -4 to +4 hours
focus_range = (-4, 4)
hourly_mask = (avg_impact.index >= focus_range[0]) & (avg_impact.index <= focus_range[1])
plt.plot(avg_impact.index[hourly_mask], smooth(avg_impact['doge'][hourly_mask]*100), label='DOGE (hourly, smoothed)', color='tab:blue', lw=3)
plt.plot(avg_impact.index[hourly_mask], smooth(avg_impact['btc'][hourly_mask]*100), label='BTC (hourly, smoothed)', color='tab:orange', lw=3)

if avg_impact_5m is not None:
    min_mask = (avg_impact_5m.index >= focus_range[0]) & (avg_impact_5m.index <= focus_range[1])
    plt.plot(avg_impact_5m.index[min_mask], smooth(avg_impact_5m['doge'][min_mask]*100, 21), label='DOGE (5-min, smoothed)', color='tab:blue', linestyle='dashed', lw=2)
    plt.plot(avg_impact_5m.index[min_mask], smooth(avg_impact_5m['btc'][min_mask]*100, 21), label='BTC (5-min, smoothed)', color='tab:orange', linestyle='dashed', lw=2)

plt.axvline(0, color='red', linestyle='--', lw=2, label='Elon tweet')
plt.xlabel('Hours from Elon tweet', fontsize=13)
plt.ylabel('Average Return (%)', fontsize=13)
plt.title('DOGE & BTC Avg Return Around Elon Tweets (±4h, Smoothed)', fontsize=15)
plt.legend(fontsize=11, loc='upper right', frameon=True)
plt.tight_layout()
plt.savefig('elon_impact.png', dpi=200)

# --- INSIGHTS ---

# --- Tabular and Text Insights ---
from tabulate import tabulate
def get_stats(avg_impact):
    peak_doge = avg_impact.loc[avg_impact['doge'].idxmax(), 'doge'] * 100
    min_doge = avg_impact.loc[avg_impact['doge'].idxmin(), 'doge'] * 100
    peak_btc = avg_impact.loc[avg_impact['btc'].idxmax(), 'btc'] * 100
    min_btc = avg_impact.loc[avg_impact['btc'].idxmin(), 'btc'] * 100
    post_event = avg_impact.loc[avg_impact.index > 0].head(4)
    pre_event = avg_impact.loc[avg_impact.index < 0].tail(4)
    mean_post_doge = post_event['doge'].mean() * 100
    mean_pre_doge = pre_event['doge'].mean() * 100
    mean_post_btc = post_event['btc'].mean() * 100
    mean_pre_btc = pre_event['btc'].mean() * 100
    return dict(
        mean_pre_doge=mean_pre_doge, mean_post_doge=mean_post_doge,
        mean_pre_btc=mean_pre_btc, mean_post_btc=mean_post_btc,
        peak_doge=peak_doge, min_doge=min_doge,
        peak_btc=peak_btc, min_btc=min_btc
    )

print("\n--- SUMMARY TABLE: EVENT IMPACT ---")
rows = []
stats_hourly = get_stats(avg_impact)
rows.append(['Hourly', f"{stats_hourly['mean_pre_doge']:.3f}", f"{stats_hourly['mean_post_doge']:.3f}", f"{stats_hourly['mean_pre_btc']:.3f}", f"{stats_hourly['mean_post_btc']:.3f}"])
if avg_impact_5m is not None:
    stats_5m = get_stats(avg_impact_5m)
    rows.append(['5-min', f"{stats_5m['mean_pre_doge']:.3f}", f"{stats_5m['mean_post_doge']:.3f}", f"{stats_5m['mean_pre_btc']:.3f}", f"{stats_5m['mean_post_btc']:.3f}"])
else:
    stats_5m = None
    rows.append(['5-min', 'N/A', 'N/A', 'N/A', 'N/A'])
print(tabulate(rows, headers=['Resolution', 'DOGE 4h Before', 'DOGE 4h After', 'BTC 4h Before', 'BTC 4h After'], tablefmt='github'))

def interpret(stats, label):
    if stats is None:
        print(f"[{label}] No data available.")
        return
    print(f"\n[{label}] DOGE: Avg return 4h before: {stats['mean_pre_doge']:.3f}% | 4h after: {stats['mean_post_doge']:.3f}%")
    print(f"[{label}] BTC:  Avg return 4h before: {stats['mean_pre_btc']:.3f}% | 4h after: {stats['mean_post_btc']:.3f}%")
    print(f"[{label}] DOGE: Max avg return: {stats['peak_doge']:.3f}% | Min: {stats['min_doge']:.3f}%")
    print(f"[{label}] BTC:  Max avg return: {stats['peak_btc']:.3f}% | Min: {stats['min_btc']:.3f}%")
    if stats['mean_post_doge'] > stats['mean_pre_doge']:
        print(f"[{label}] Interpretation: DOGE returns increase after Elon tweets. Positive short-term impact.")
    else:
        print(f"[{label}] Interpretation: No clear positive effect on DOGE after Elon tweets.")
    if stats['mean_post_btc'] > stats['mean_pre_btc']:
        print(f"[{label}] BTC also shows a positive drift after Elon tweets, but effect is smaller.")
    else:
        print(f"[{label}] BTC does not show a consistent positive drift after Elon tweets.")

interpret(stats_hourly, 'Hourly')
interpret(stats_5m, '5-min')

print("\nBusiness/Trading Insight: If DOGE returns reliably increase after Elon tweets, this could be used for short-term trading signals. However, effect sizes are small and may not be robust to transaction costs or slippage. Always validate on out-of-sample data.")

# --- B. HOURLY GRANGER CAUSALITY ANALYSIS ---
# Build a DataFrame of hourly returns with event markers
all_returns = pd.DataFrame({
    'doge': doge_hourly['returns'],
    'btc': btc_hourly['returns']
})
all_returns = all_returns.dropna()


# Mark hours after an Elon tweet (e.g., next 4 hours) using merged musk_events
all_returns['after_elon'] = 0
for event_time in musk_events['event_time'].dropna():
    for h in range(1, 5):
        t = event_time + timedelta(hours=h)
        if t in all_returns.index:
            all_returns.at[t, 'after_elon'] = 1

# Subset: only hours after Elon tweets
after_elon_df = all_returns[all_returns['after_elon'] == 1]

# Granger causality: does DOGE returns after Elon tweets help predict BTC returns?
# (and vice versa)
if len(after_elon_df) > 20:
    print('\nGranger causality (DOGE→BTC, after Elon tweets, hourly):')
    try:
        res1 = grangercausalitytests(after_elon_df[['btc', 'doge']], maxlag=4, verbose=False)
        for lag in range(1, 5):
            pval = res1[lag][0]['ssr_ftest'][1]
            print(f'  Lag {lag}: p-value={pval:.4f}')
    except Exception as e:
        print('  Error:', e)
    print('\nGranger causality (BTC→DOGE, after Elon tweets, hourly):')
    try:
        res2 = grangercausalitytests(after_elon_df[['doge', 'btc']], maxlag=4, verbose=False)
        for lag in range(1, 5):
            pval = res2[lag][0]['ssr_ftest'][1]
            print(f'  Lag {lag}: p-value={pval:.4f}')
    except Exception as e:
        print('  Error:', e)
else:
    print('Not enough hourly data after Elon tweets for Granger causality test.')
