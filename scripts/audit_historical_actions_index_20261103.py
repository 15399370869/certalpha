"""Re-evaluate eight scoped actions and historical index source evidence."""
import hashlib
import json
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from certalpha.csmar_settlement import _identity, normalize_dividends
from certalpha.special_action_guard import SPECIAL_EVENTS
from certalpha import csmar_loader as loader


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    out = ROOT/'certalpha_runs/historical_pit_hardening_20261103_v1'
    selected, files = [], {}
    for p in sorted((ROOT/'data_csmar/CD_Dividend').glob('*.parquet')):
        if p.name[:4].isdigit() and int(p.name[:4]) > 2016:
            continue
        frame = pd.read_parquet(p)
        frame = frame[frame.Stkcd.astype(str).isin({k[0] for k in SPECIAL_EVENTS})]
        matches = [(i, r) for i, r in frame.iterrows() if _identity(r) in SPECIAL_EVENTS]
        if matches:
            files[str(p)] = sha(p)
            selected.extend({**r.to_dict(), 'source_ref': str(p)+f'#row={i}',
                'source_sha256': files[str(p)]} for i, r in matches)
    package = normalize_dividends(selected,
        dictionary_path=ROOT/'data/shufe_raw/_dicts/CD_Dividend.txt',
        cash_basis='supplier_reported_net', source_files=files)
    if set(tuple(r['event_key']) for r in package['rejected']) != set(SPECIAL_EVENTS) or package['accepted_rows']:
        raise ValueError('known special-event quarantine coverage mismatch')
    (out/'special_action_quarantine.json').write_text(json.dumps(package, ensure_ascii=False, indent=2), encoding='utf-8')
    market = loader._load_table('IDX_Idxtrd')
    calendar = pd.DatetimeIndex(sorted(pd.to_datetime(market.loc[market.Indexcd.astype(str).eq('000300'), 'Idxtrd01']).dropna().unique()))
    indices = []
    index_sources = {str(p): sha(p) for p in sorted((ROOT/'data_csmar/IDX_Samples').glob('*.parquet'))}
    for code, first in [('000300', '2012-01-01'), ('000852', '2014-10-17')]:
        dates = calendar[(calendar >= first) & (calendar <= '2016-12-31')]
        mask = loader.universe_mask_from_events(dates, None, index_code=code)
        detail = mask.attrs['universe_coverage']
        counts = mask.sum(axis=1)
        indices.append({k:v for k,v in detail.items() if k != 'daily'} | {
            'start': first, 'end': '2016-12-31', 'sessions': len(dates),
            'min_members': int(counts.min()), 'max_members': int(counts.max()),
            'formal_pit_admitted': False,
            'missing_evidence': ['contemporaneous initial constituent publication',
                'per-adjustment original announcement and availability timestamp',
                'complete event-to-source identity binding'],
            'search_outcome': 'Public launch-notice lead found, no full historically published constituent roster verified.'})
    report = {'indices': indices, 'event_sources_sha256': index_sources,
        'seed_files_sha256': {str(p): sha(p) for p in sorted((ROOT/'data_csmar/universe_snapshots').glob('*')) if p.is_file()},
        'search_leads': ['https://paper.cnstock.com/html/2014-09/18/node_507.htm', 'https://www.csindex.com.cn/'],
        'boundary': 'No new seed published; constant membership count does not establish original availability.'}
    (out/'index_evidence_status.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'actions_rejected': package['rejected_rows'], 'indices': [{k:i[k] for k in
        ('index_code', 'status', 'sessions', 'min_members', 'max_members')} for i in indices]}, ensure_ascii=False))


if __name__ == '__main__':
    main()
