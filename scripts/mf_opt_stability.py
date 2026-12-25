"""Paired signal comparisons on historical pools, no execution claims for extra panels."""
import argparse
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

from certalpha.mf_opt import compare_signal
from scripts.prepare_mf_opt import BASE, ROOT, START, digest, read, checked_base


def scores(panel):
    close = panel["close"]
    v = panel["volume"]
    member = panel["universe_member"].eq(1)
    def rank(x):
        return 2*x.where(member).replace([np.inf,-np.inf], np.nan).rank(axis=1,pct=True)-1
    a = rank(-(close/close.shift(20)-1)-v.rolling(20).corr(close))
    b = rank(-v.rolling(5).corr(close).rolling(10).mean())
    return (.3*a+.7*b).where(close.gt(0))


def roster(panel, root):
    # Use the separate source for end-of-day membership only. Do not reuse
    # the legacy event reconstruction or certify execution for this pool.
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from index_pit.pit import mask, BASE as roster_dir
    dates=panel.index
    cols=panel["close"].columns
    m=mask("000852",str(dates[0].date()),str(dates[-1].date()),cols)
    if not m.index.equals(dates) or not m.sum(axis=1).eq(1000).all():
        raise ValueError("independent index dates or size differ")
    previous = panel["universe_member"]
    diff = (m != previous).sum(axis=0)
    meta=dict(source="index_pit/v1/000852.parquet", file_sha256=digest(roster_dir/"000852.parquet"),
              n_days=len(m), changes=diff[diff>0].to_dict(), legacy_status="INCOMPLETE",
              scope="end-of-day research only")
    (root/"roster.json").write_text(json.dumps(meta,indent=2))
    return m


def compare(root):
    rows, stats = [],[]
    for name, start in [("earlier_hs300","2023-01-01"),("hs300",START),("zz1000",START)]:
        if name=="hs300":
            panel = checked_base()
            industry = pd.read_parquet(BASE/"industry.parquet").loc[panel.index]
        else:
            tag = name.removeprefix("earlier_")
            src = root/f"{tag}.parquet"
            meta = read(root/f"{tag}.json")
            if digest(src)!=meta["file_sha256"] or (name!="zz1000" and not meta["universe_coverage"]["membership_complete"]):
                raise ValueError("historical pool incomplete or altered")
            panel = pd.read_parquet(src)
            if name=="zz1000":
                m=roster(panel,root)
                panel=pd.concat({f:panel[f] for f in ("close","volume","open","industry")}
                                | {"universe_member":m},axis=1)
            industry = panel["industry"].apply(lambda s:s.astype("string").str.extract(
                r"^(\d{2})\d{4}$",expand=False))
        score = scores(panel)
        for step in [5,10]:
            frame, s = compare_signal(panel, industry, score, start, step, name)
            rows.append(frame)
            stats.append(s)
    pd.concat(rows).to_csv(root/"stability_by_date.csv",index=False)
    df=pd.DataFrame(stats)
    df.to_csv(root/"stability.csv",index=False)
    print(df[["universe","step","paired_dates","min_scores","before_icir","after_icir","ci95"]].to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=ROOT)
    compare(parser.parse_args().root)
