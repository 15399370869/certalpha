"""Reproducible CSMAR historical replay, explicitly not independent evaluation."""
from __future__ import annotations
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from certalpha.evaluation_protocol import content_hash
from certalpha.portfolio_execution import REQUIRED_FIELDS, safe_portfolio_execution
from certalpha.statistical_validation import InferencePolicy, statistical_report
from certalpha.trade_journal import export_csv, validate_journal

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    policy = InferencePolicy(horizon=5)
    plan = {'created_utc':datetime.now(timezone.utc).isoformat(),
            'formula':'close / close.shift(20) - 1', 'direction':1,
            'universe':'hs300','start':'2022-01-01','end':'2022-09-30',
            'label':'adjusted_close(t+5)/adjusted_open(t+1)-1',
            'policy':asdict(policy),'purpose':'historical engineering replay; previously used data, not independent evidence'}
    (root/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
    from certalpha.pit_data import get_panel, get_corporate_actions
    pit = get_panel(sorted(REQUIRED_FIELDS | {'limit_status_known'}), universe='hs300',
                    start=plan['start'],end=plan['end'],asof_rule='after_close',adjustment='csmar_total_return')
    panel = pit.data
    close, opening = panel['close'], panel['open']
    factor = close / close.shift(20) - 1
    fwd = close.shift(-5)/opening.shift(-1)-1
    actions = get_corporate_actions(codes=close.columns.tolist(),start=plan['start'],end=plan['end'])
    port = safe_portfolio_execution(factor,panel,corporate_actions=actions['rows'])
    from certalpha.prescreen import daily_rank_ic
    ic = daily_rank_ic(factor.where(panel['universe_member'].fillna(False)),fwd).reindex(panel.index)
    report = statistical_report(ic,direction=1,policy=policy,journal=port.get('trade_journal'))
    result = {'schema':'certalpha.statistical-journal-validation/v1','plan':plan,
              'source':pit.metadata,'corporate_actions':actions['metadata'],
              'portfolio_execution':port,'statistical_report':report}
    if port.get('trade_journal'):
        journal = port['trade_journal']
        replay_returns = validate_journal(journal)
        if journal.get('complete'):
            assert abs(np.prod(1+np.array(replay_returns))-1-port['summary']['net_return']) < 1e-10
        for table in ('daily','trades','orders','positions','actions'):
            (root/f'{table}.csv').write_bytes(export_csv(journal,table))
        (root/'journal.json').write_text(json.dumps(journal,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf-8')
        result['reconciliation'] = {'status':'pass' if journal.get('complete') else 'partial_prefix_only','daily_rows':len(journal['daily']),
                                    'fills':len(journal['trades']),'sha256':journal['sha256']}
    result['sha256'] = content_hash(result)
    (root/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf-8')
    print(json.dumps({'output':str(root),'status':port['status'],
        'reason':port.get('reason'),'reconciliation':result.get('reconciliation'),
        'formal_verdict':report['formal_verdict']},ensure_ascii=False))

if __name__ == '__main__': main()
