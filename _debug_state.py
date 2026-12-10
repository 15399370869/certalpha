import json
d = json.load(open(r'certalpha_runs/market_current/hmm_latest.json', 'r', encoding='utf-8'))
s = d['payload']['series']
uniq = sorted(set(r['state'] for r in s))
for st in uniq:
    print(f'  repr: {st!r}')
    print(f'  bytes: {st.encode("utf-8")}')
    print(f'  len: {len(st)} chars')
print('---')
# Check exact frontend states match
frontend = ['趋势上涨','震荡上涨','震荡下跌','趋势下跌','未确定','二态·上行端','二态·下行端']
for st in uniq:
    if st not in frontend:
        print(f'UNMATCHED STATE: {st!r}')
    else:
        print(f'MATCHED: {st!r}')