import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import glob
from datetime import timedelta
from textblob import TextBlob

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
    price_col = next((c for c in df.columns if c.lower() in ['close', 'price']), None)
    if price_col:
        df[price_col] = pd.to_numeric(df[price_col], errors='coerce')
        df['returns'] = df[price_col].pct_change()
    return df

doge_hourly = load_hourly_csv(DOGE_HOURLY_PATH)
btc_hourly = load_hourly_csv(BTC_HOURLY_PATH)

def load_musk_events():
    dfs = []
    # 1. Quote tweets
    q = pd.read_csv(MUSK_QUOTES_PATH)
    if 'musk_quote_created_at' in q.columns:
        q['event_time'] = pd.to_datetime(q['musk_quote_created_at'], errors='coerce')
        q['text'] = q['musk_quote_tweet'] if 'musk_quote_tweet' in q.columns else ''
        dfs.append(q[['event_time', 'text']])
    # 2. All Musk posts
    try:
        a = pd.read_csv(MUSK_ALL_PATH)
        for col in ['created_at', 'timestamp', 'date', 'Datetime', 'Datetime_UTC']:
            if col in a.columns:
                a['event_time'] = pd.to_datetime(a[col], errors='coerce')
                break
        text_col = next((c for c in a.columns if 'text' in c.lower()), None)
        if 'event_time' in a.columns and text_col:
            a['text'] = a[text_col]
            dfs.append(a[['event_time', 'text']])
    except Exception as e:
        print(f"Warning: Could not load all_musk_posts.csv: {e}")
    all_events = pd.concat(dfs, ignore_index=True)
    all_events = all_events.dropna(subset=['event_time'])
    all_events['event_time'] = all_events['event_time'].dt.tz_localize(None)
    all_events = all_events.drop_duplicates(subset=['event_time'])
    return all_events

musk_events = load_musk_events()

# --- FILTER: DOGE/BTC-related, sentiment ---
def classify_event(row):
    text = str(row['text']).lower()
    if 'doge' in text or 'dogecoin' in text:
        asset = 'DOGE'
    elif 'btc' in text or 'bitcoin' in text:
        asset = 'BTC'
    else:
        asset = 'OTHER'
    # Sentiment
    blob = TextBlob(str(row['text']))
    polarity = blob.sentiment.polarity
    if polarity > 0.1:
        sentiment = 'positive'
    elif polarity < -0.1:
        sentiment = 'negative'
    else:
        sentiment = 'neutral'
    return pd.Series({'asset': asset, 'sentiment': sentiment})

musk_events = musk_events.copy()
musk_events[['asset', 'sentiment']] = musk_events.apply(classify_event, axis=1)

# --- ANALYSIS: For each (asset, sentiment) group, plot event impact ---
window_hours = 12
results = {}
for asset in ['DOGE', 'BTC']:
    for sentiment in ['positive', 'negative']:
        filtered = musk_events[(musk_events['asset'] == asset) & (musk_events['sentiment'] == sentiment)]
        if len(filtered) < 5:
            continue
        impact_results = []
        for _, row in filtered.iterrows():
            event_time = row['event_time']
            window_start = event_time - timedelta(hours=window_hours)
            window_end = event_time + timedelta(hours=window_hours)
            if asset == 'DOGE':
                ret = doge_hourly.loc[window_start:window_end]['returns']
            else:
                ret = btc_hourly.loc[window_start:window_end]['returns']
            merged = pd.DataFrame({'returns': ret})
            merged['hours_from_event'] = (merged.index - event_time).total_seconds() / 3600
            merged['event_time'] = event_time
            impact_results.append(merged)
        impact_df = pd.concat(impact_results)
        avg_impact = impact_df.groupby('hours_from_event')['returns'].mean()
        results[(asset, sentiment)] = avg_impact

# --- PLOT ---
plt.figure(figsize=(10,6))
sns.set(style="whitegrid")
colors = {'DOGE': 'tab:blue', 'BTC': 'tab:orange'}
linestyles = {'positive': '-', 'negative': '--'}
for (asset, sentiment), avg_impact in results.items():
    label = f"{asset} ({sentiment})"
    plt.plot(avg_impact.index, avg_impact.values*100, label=label, color=colors[asset], linestyle=linestyles[sentiment], lw=2)
plt.axvline(0, color='red', linestyle='--', lw=2, label='Elon tweet')
plt.xlabel('Hours from Elon tweet', fontsize=13)
plt.ylabel('Average Return (%)', fontsize=13)
plt.title('DOGE/BTC Avg Return Around Elon Tweets\nBy Asset Mention & Sentiment', fontsize=15)
plt.legend(fontsize=11, loc='upper right', frameon=True)
plt.tight_layout()
plt.savefig('elon_impact_by_type.png', dpi=200)
print("Saved: elon_impact_by_type.png")
