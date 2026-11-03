"""Replay a development candidate and frozen baseline under identical inputs.

This CLI is intentionally development-only. Forward data requires the central
one-shot worker and a newly registered contract; this command cannot certify it.
"""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
from certalpha.portfolio_execution import run_portfolio_execution
from certalpha.strict_execution_inputs import compare_execution_journals
from certalpha.evaluation_protocol import content_hash
from certalpha.csmar_settlement import require_settlement_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('candidate', 'baseline', 'panel', 'coverage', 'opening', 'actions', 'output'):
        p.add_argument('--' + name, required=True)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    registry = root / 'profiles/pku_certalpha/evaluation_protocol_registry_opening_v1.json'
    # Fixed development boundary: must never turn a generic CLI into a holdout
    # bypass or read the prediction files before checking the input dates.
    for path in (args.panel, args.candidate, args.baseline):
        # Read only the date index for the access-boundary check, not values.
        index = pd.DatetimeIndex(pd.read_parquet(path, columns=[]).index)
        if index.empty or index.max() >= pd.Timestamp('2026-10-27'):
            raise ValueError('empty or forward interval prohibited; use centrally bound one-shot worker')
    panel = pd.read_parquet(args.panel)
    scores = {name: pd.read_parquet(getattr(args, name)) for name in ('candidate', 'baseline')}
    panel.attrs['universe_coverage'] = json.loads(Path(args.coverage).read_text(encoding='utf-8'))
    opening = json.loads(Path(args.opening).read_text(encoding='utf-8'))
    actions = json.loads(Path(args.actions).read_text(encoding='utf-8'))
    if isinstance(actions, dict):
        actions = require_settlement_rows(actions)
    paths = [Path(getattr(args, k)) for k in ('candidate', 'baseline', 'panel', 'coverage', 'opening', 'actions')] + [registry]
    manifest = {'schema': 'certalpha.strict-pair-development/v1', 'independent_evaluation': False,
        'prior_development_exposure': True,
        'inputs_sha256': {str(f.resolve()): hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}}
    # The destination is exclusive, so reruns cannot overwrite a failed result.
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'input_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    results = {}
    try:
        for name, score in scores.items():
            if not score.index.equals(panel.index) or not score.columns.equals(panel['close'].columns):
                raise ValueError('candidate/baseline must cover the exact frozen panel axes')
            results[name] = run_portfolio_execution(score, panel, corporate_actions=actions,
                opening_auction_rows=opening, protocol_registry_path=str(registry))
            (output / f'{name}.json').write_text(json.dumps(results[name], ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        comparison = compare_execution_journals(results['candidate']['trade_journal'], results['baseline']['trade_journal'])
        comparison['input_manifest_sha256'] = content_hash(manifest)
        (output / 'comparison.json').write_text(json.dumps(comparison, indent=2), encoding='utf-8')
    except Exception as exc:
        (output / 'failure.json').write_text(json.dumps({'status': 'FAILED', 'reason': str(exc)}), encoding='utf-8')
        raise


if __name__ == '__main__':
    main()
