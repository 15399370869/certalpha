import json
d = json.load(open(r'certalpha_runs/market_current/hmm_latest.json', 'r', encoding='utf-8'))
s = d['payload']['series']
uniq = sorted(set(r['state'] for r in s))
for st in uniq:
    print(st.encode('utf-8').hex(), '->', repr(st))
print('---')
for st in uniq:
    print(st)