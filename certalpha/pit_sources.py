"""Versioned daily membership for new research, independent of joint panel coverage."""
from __future__ import annotations

import re
import numpy as np
import pandas as pd

CURRENT = "periods_roster_v2"
LEGACY = "legacy_v1"
SIZES = {"000300":300, "000510":500, "000852":1000, "000905":500,
         "000016":50, "000906":800, "399006":100, "932000":2000, "000688":50}


def check_version(version):
    if version not in (CURRENT, LEGACY):
        raise ValueError(f"unknown PIT source version: {version}")


def validate_members(code, day, members):
    if members is None or not isinstance(members,(np.ndarray, tuple, list)):
        raise ValueError(f"{code} {day}: missing roster")
    if not len(members) or any(not isinstance(v,str) or not re.fullmatch(r"[0-9]{6}",v) for v in members):
        raise ValueError(f"{code} {day}: invalid security identity")
    if len(set(members)) != len(members) or len(members) != SIZES.get(code,len(members)):
        raise ValueError(f"{code} {day}: duplicate members or invalid cardinality")
    return list(members)


def daily_mask(dates, codes, index_code):
    # The joint market + finance snapshot has an earlier end than the EOD
    # rosters. Bind the latter directly, without claiming joint availability.
    from . import index_pit_v1 as v
    dates = pd.DatetimeIndex(dates)
    if (dates.empty or dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing
            or dates.tz is not None or not dates.equals(dates.normalize())):
        raise ValueError("membership needs ordered unique local trading dates")
    code = str(index_code).zfill(6)
    if code not in {x[0] for x in v.POOLS.values()}:
        raise ValueError("unknown historical index "+code)
    info = v.snapshot()
    file = code+".parquet"
    sha = info["rosters"][file]
    path = v.checked(v.BASE/"v1"/file,sha)
    days = dates.strftime("%Y-%m-%d")
    t = pd.read_parquet(path,filters=[("day",">=",days[0]),("day","<=",days[-1])])
    if t.day.duplicated().any():
        raise ValueError("duplicate index dates")
    rows = t.set_index("day").reindex(days)
    groups = []
    for day, row in rows.iterrows():
        if pd.isna(row.research_ok) or not row.research_ok or pd.notna(row.issue) and str(row.issue).strip():
            raise ValueError(f"{code} {day}: historical roster unavailable or unresolved ({row.issue})")
        groups.append(validate_members(code, day, row.members))
    cols = sorted(set().union(*groups)) if codes is None else [str(c).zfill(6) for c in codes]
    ix = {c:i for i,c in enumerate(cols)}
    if len(cols)!=len(ix):
        raise ValueError("duplicate market columns")
    mask = np.zeros((len(days),len(cols)),dtype=bool)
    daily = []
    for i, members in enumerate(groups):
        missing = sorted(set(members)-ix.keys())
        positions = [ix[c] for c in members if c in ix]
        mask[i,positions] = True
        daily.append(dict(date=days[i], expected_members=len(members), reconstructed_members=len(members),
                          panel_members=len(positions), missing_panel_codes=missing,
                          coverage=len(positions)/len(members), membership_complete=not missing))
    complete = all(x["membership_complete"] for x in daily)
    out = pd.DataFrame(mask,index=dates,columns=cols)
    out.attrs["universe_coverage"] = dict(schema="certalpha.universe-coverage/v2",
        status="COMPLETE_RECONSTRUCTED" if complete else "INCOMPLETE", membership_complete=complete,
        historical_publication_verified=False, all_fields_pit_certified=False,
        index_code=code, source="index_pit/v1", available_at="market_close",
        source_version=CURRENT, snapshot_sha256=v.PIN, roster_sha256=sha, daily=daily,
        requested_range=dict(start=days[0],end=days[-1]))
    return out
