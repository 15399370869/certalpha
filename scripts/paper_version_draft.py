"""Export review-only version proposals from immutable paper account contracts."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from certalpha.paper_version_draft import draft


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('contracts', nargs='+', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for path in args.contracts:
        result = draft(json.loads(path.read_text(encoding='utf8')))
        with (args.out / (path.stem + '.draft.json')).open('x', encoding='utf8') as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2, allow_nan=False)
