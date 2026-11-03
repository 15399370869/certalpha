"""Reproducible, development-only data coverage and forward-readiness audit."""
from pathlib import Path
import json
import pandas as pd
from certalpha.pit_data import get_panel, _suspension_panels
from certalpha.portfolio_forward_plan import inspect_plan_readiness


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / 'certalpha_runs/backtest_repair_20261029'
    out.mkdir(parents=True, exist_ok=True)
    def save(name, data):
        (out / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    p = get_panel(['close', 'has_market_row', 'universe_member'], 'hs300',
                  '2021-11-01', '2023-08-31', asof_rule='after_close')
    mask = p.data['universe_member'].astype(bool)
    market = p.data['has_market_row'].astype(bool)
    suspended = _suspension_panels(mask.index, mask.columns)['is_suspended']
    daily = [{'date': str(d.date()), 'members': int(mask.loc[d].sum()),
              'market_rows': int((mask.loc[d] & market.loc[d]).sum()),
              'missing_market_codes': mask.columns[(mask.loc[d] & ~market.loc[d]).values].tolist()}
             for d in mask.index]
    save('pit_coverage.json', {'query': p.metadata['query'], 'universe_coverage': p.metadata['universe_coverage'],
                              'daily_market_coverage': daily})
    rows = [{'date': r['date'], 'instrument': c,
             'full_day_suspension_record': bool(suspended.at[pd.Timestamp(r['date']), c])}
            for r in daily for c in r['missing_market_codes']]
    missing = {'missing_market_cells': len(rows), 'full_day_suspensions': sum(r['full_day_suspension_record'] for r in rows),
               'unexplained_cells': sum(not r['full_day_suspension_record'] for r in rows), 'rows': rows}
    save('missing_market_classification.json', missing)
    early = get_panel(['close', 'has_market_row', 'universe_member'], 'hs300',
                      '2012-01-01', '2012-01-06', asof_rule='after_close')
    save('early_pit_query.json', early.metadata)
    readiness = inspect_plan_readiness(root / 'certalpha_runs/research_evidence_hardening_20261026/portfolio_forward_plan.json')
    save('forward_readiness.json', readiness)
    print(json.dumps({'development_sessions': len(mask), 'member_min': int(mask.sum(axis=1).min()),
        'member_max': int(mask.sum(axis=1).max()), 'missing_market_cells': len(rows),
        'unexplained_cells': missing['unexplained_cells'], 'forward_status': readiness['status']}, indent=2))


if __name__ == '__main__':
    main()
