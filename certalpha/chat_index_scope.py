"""Date boundaries of the pinned daily component source used by the two web forms."""
from functools import lru_cache
import json

import pandas as pd
from . import index_pit_v1 as pit


@lru_cache(maxsize=1)
def index_windows():
    # This cache supplies UI hints and early rejection only. The reader rechecks
    # the actual data, source pins and calendar for each execution.
    info = json.loads(pit.checked(pit.ROOT12 / 'snapshot.json', pit.PIN12).read_bytes())
    windows = {}
    for pool, (code, name) in pit.POOLS.items():
        filename = code + '.parquet'
        path = pit.checked(pit.BASE / 'v1' / filename, info['rosters'][filename])
        days = pd.read_parquet(path, columns=['day','research_ok'])
        days = days[days.day.between(pit.FIRST, pit.LAST)]
        windows[pool] = dict(id=pool, code=code, name=name, start=days.day.iloc[0],
                             end=days.day.iloc[-1], blocked=days.day[~days.research_ok].tolist())
    return windows


def history_start(pool, start, end):
    window = index_windows()[pool]
    if start < pit.FIRST[:4] + '-01-01' or end > window['end']:
        raise ValueError(f"十指数联合数据范围为 {pit.FIRST} 至 {window['end']}，请调整申请日期")
    if end < window['start']:
        raise ValueError(f"{window['name']} 的可用成分始于 {window['start']}")
    blocked = [d for d in window['blocked'] if start <= d <= end]
    if blocked:
        raise ValueError(f"{window['name']} 成分待核，首日 {blocked[0]}，共 {len(blocked)} 日，请调整区间")
    # Preserve a calendar request starting on the Jan 1 holiday.
    return max(start, window['start']) if window['start'] > pit.FIRST else start

