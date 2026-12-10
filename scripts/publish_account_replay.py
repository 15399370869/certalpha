"""Append one accepted historical simulation day to the website's account overview."""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.simulation_dashboard.data import (apply_dated_update, load_snapshot,
                                               read_json, validate_update_source)


def publish(input_path, entry, updates_dir):
    body = read_json(input_path)
    snapshot = load_snapshot(entry)
    validate_update_source(body, len(snapshot['metrics']))
    apply_dated_update(snapshot['metrics'], body, snapshot['overview_day'],
                       snapshot['execution']['capital_cny'])
    destination = Path(updates_dir) / (body['day'] + '.json')
    if destination.exists():
        raise FileExistsError(f'该估值日已经发布：{destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(body, ensure_ascii=False, indent=2).encode('utf-8') + b'\n'
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix='.pending-', suffix='.json',
                                         delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.rename(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='已完成回测的单日账户权益包')
    parser.add_argument('--catalog', type=Path, default=ROOT / 'certalpha_runs/simulation_dashboard/catalog.json')
    parser.add_argument('--updates-dir', type=Path,
                        default=ROOT / 'certalpha_runs/simulation_dashboard/account_updates')
    args = parser.parse_args()
    entry = next(row for row in read_json(args.catalog)['datasets']
                 if row['id'] == 'full-market-20261103')
    print(publish(args.input, entry, args.updates_dir))


if __name__ == '__main__':
    main()
