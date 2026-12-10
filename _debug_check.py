"""Quick check: compare HMM series close vs market.csv and examine data issues."""
import json, csv
from collections import Counter

# Load market data
market = {}
for r in csv.DictReader(open(r'certalpha_runs/market_current/market.csv', 'r', encoding='utf-8')):
    market[r['date']] = float(r['close'])

# Load HMM
d = json.load(open(r'certalpha_runs/market_current/hmm_latest.json', 'r', encoding='utf-8'))
series = d['payload']['series']

print(f"Series length: {len(series)}")
print(f"First: {series[0]['date']} close={series[0]['close']}")
print(f"Last: {series[-1]['date']} close={series[-1]['close']}")
print(f"State dist: {dict(Counter(r['state'] for r in series))}")
print(f"Label dist: {dict(Counter(r.get('label_level',0) for r in series))}")

# Compare close values
mismatches = 0
missing = 0
for r in series:
    date = r['date']
    hmm_c = r['close']
    market_c = market.get(date)
    if market_c is None:
        missing += 1
        continue
    if abs(hmm_c - market_c) > 0.01:
        mismatches += 1
        if mismatches <= 5:
            print(f"  MISMATCH {date}: hmm={hmm_c}, market={market_c}")

print(f"Close mismatches: {mismatches}, missing dates in market: {missing}")

# Check training_end vs date
bad_train = [r for r in series if r['training_end'] >= r['date']]
print(f"training_end >= date violations: {len(bad_train)}")
if bad_train:
    for r in bad_train[:3]:
        print(f"  {r['date']} training_end={r['training_end']}")

# Check forecast
fc = d['payload']['forecast']
print(f"Forecast as_of: {fc['as_of']}, target: {fc.get('target_session')}")
probs = fc['probabilities']
print(f"Probs: {list(probs.keys())} sum={sum(probs.values())}")

# Check latest
lat = d['payload']['latest']
print(f"Latest: date={lat['date']}, state={lat['state']}, conf={lat['confidence']}")