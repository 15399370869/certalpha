"""Audit dictionary-bound corporate actions without opening a forward label.

The output retains every rejected event and cannot be partially exported for
strict execution. Use --cash-basis to explicitly choose the supplier scenario.
"""
import argparse
import json
from pathlib import Path
import pandas as pd

from certalpha import csmar_loader
from certalpha.csmar_settlement import load_csmar_settlement_package


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', default='2021-11-01')
    parser.add_argument('--end', default='2023-08-31')
    parser.add_argument('--index-code', default='000300')
    parser.add_argument('--cash-basis', required=True,
                        choices=['supplier_reported_net', 'supplier_reported_gross'])
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.end >= '2026-10-27':
        raise ValueError('development-only audit; forward interval is prohibited')
    root = Path(__file__).resolve().parents[1]
    dates = pd.date_range(args.start, args.end)
    # Calendar days are used only to replay membership events, not to infer
    # exchange trading sessions or forward maturity.
    mask = csmar_loader.universe_mask_from_events(dates, None, args.index_code)
    codes = mask.columns[mask.any(axis=0)].tolist()
    package = load_csmar_settlement_package(root=root, data_dir=csmar_loader.CSMAR_DIR,
        codes=codes, start=args.start, end=args.end, cash_basis=args.cash_basis)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(package, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({k: package[k] for k in ('status', 'source_rows', 'accepted_rows',
        'rejected_rows', 'reason_counts', 'date_mapping_verified', 'formal_evaluation_authorized')}, indent=2))


if __name__ == '__main__':
    main()
