"""Run one Kelly allocation from an explicit JSON request.

Usage: python -m scripts.kelly_allocate request.json result.json
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from certalpha.kelly import KellyConfig, allocate_cross_section, allocate_timing, allocate_meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding='utf-8'))
    mode = request.pop('layer')
    functions = {'cross_section': allocate_cross_section, 'timing': allocate_timing, 'meta': allocate_meta}
    if mode not in functions:
        raise ValueError('layer must be cross_section, timing or meta')
    data = request.pop('returns')
    returns = pd.DataFrame(data['values'], columns=data['columns'], index=pd.to_datetime(data['available_at']))
    if 'config' in request:
        defaults = {'timing': {'lookback': 10, 'min_samples': 10, 'max_weight': 1.},
                    'meta': {'max_weight': .35}}.get(mode, {})
        request['config'] = KellyConfig(**(defaults | request['config']))
    result = functions[mode](returns, **request)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
