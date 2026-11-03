"""Source-bound, exact-day state adjudications; never forward-filled."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / 'profiles/pku_certalpha/state_conflict_rulings_20261103_v1.json'


def registry_hash():
    return hashlib.sha256(REGISTRY.read_bytes()).hexdigest()


def load_rulings():
    rows = json.loads(REGISTRY.read_text(encoding='utf-8'))['rows']
    result = {}
    for row in rows:
        key = (row['date'], row['code'])
        if key in result:
            raise ValueError('duplicate state ruling')
        if row['publication_date'] > row['date']:
            raise ValueError('future state evidence')
        result[key] = row
    return result


def verify_ruling(row, name, flag):
    if row['expected_name'].strip().upper() != name or row['expected_suspension_st'] != flag:
        raise ValueError('state ruling source values changed')
    path = (ROOT / row['source_path']).resolve()
    if not path.is_relative_to(ROOT.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != row['source_sha256']:
        raise ValueError('state ruling announcement binding failed')
