"""Offline audit of the pinned external CSI300 CSV; never tune on returns.

Downloads are kept separately under external_data/index_constitution. Publishing
the 2021 seed does not certify the original announcement archive or the 2012 data.
"""
from pathlib import Path
import hashlib
import json
import re
import html
import pandas as pd
from certalpha import csmar_loader as c
from certalpha.universe_coverage import replay_membership

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "external_data/index_constitution/history/csi300.csv"
COMMIT = "b724386d375f281fa693032772221f0d2e2a144f"


def main():
    x = pd.read_csv(SOURCE, dtype=str)
    x["code"] = x.symbol.str.extract(r"(\d{6})")[0]
    def at(day):
        return set(x.loc[x["opt-in"].le(day) & (x["opt-out"].isna() | x["opt-out"].gt(day)), "code"])
    ev = c._load_table("IDX_Samples")
    ev = ev[ev.Indexcd.astype(str).str.zfill(6).eq("000300")].copy()
    ev["code"] = ev.Chgsmp02.astype(str).str.extract(r"(\d{6})")[0]
    ev["dt"] = pd.to_datetime(ev.Chgsmp01)
    ev["Chgsmp04"] = pd.to_numeric(ev.Chgsmp04)
    seed = {"index_code": "000300", "effective_date": "2021-10-29",
            "available_date": "2021-10-29", "members": sorted(at("2021-10-29")),
            "provider_version": "index-constitution@1.0.1:" + COMMIT,
            "source_url": f"https://github.com/unliftedq/index-constitution/blob/{COMMIT}/history/csi300.csv",
            "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            "historical_publication_verified": False,
            "retrieved_at": "2026-10-29",
            "availability_basis": "retrospective historical membership; original publication archive not certified",
            "usage": "development reconstruction; not independent holdout or archived real-time evidence"}
    dates = pd.date_range("2021-11-01", "2023-08-31", freq="D")
    codes = sorted(set(ev.code) | set(x.code))
    m = replay_membership(dates, codes, ev, "000300", seed)
    mismatch = [{"date": str(d.date()), "different_codes": sorted(set(m.columns[m.loc[d]]) ^ at(str(d.date())))}
                for d in dates if set(m.columns[m.loc[d]]) != at(str(d.date()))]
    # External history uses Friday close dates; CSMAR uses Monday sessions.
    # Only these four explicitly reviewed transitions are normalized. Never
    # globally shift unknown corporate/temporary changes or mutate raw sources.
    date_map = {"2021-12-10": "2021-12-13", "2022-06-10": "2022-06-13",
                "2022-12-09": "2022-12-12", "2023-06-09": "2023-06-12"}
    for column in ("opt-in", "opt-out"):
        x[column] = x[column].replace(date_map)
    normalized_mismatch = [{"date": str(d.date()), "different_codes": sorted(set(m.columns[m.loc[d]]) ^ at(str(d.date())))}
                           for d in dates if set(m.columns[m.loc[d]]) != at(str(d.date()))]
    report = {"source_version": seed["provider_version"], "source_sha256": seed["source_sha256"],
              "seed_2012_01_01_count": len(at("2012-01-01")), "seed_2012_admitted": False,
              "seed_2021_10_29_count": len(seed["members"]), "calendar_days_checked": len(dates),
              "daily_set_mismatches": mismatch, "events_source": "CSMAR/IDX_Samples",
              "close_to_next_session_map": date_map,
              "normalized_daily_set_mismatches": normalized_mismatch,
              "member_count_min": int(m.sum(axis=1).min()), "member_count_max": int(m.sum(axis=1).max()),
              "historical_publication_verified": False, "source_anchor": c.csmar_data_anchor()}
    out = ROOT / "certalpha_runs/backtest_repair_20261029"
    out.mkdir(parents=True, exist_ok=True)
    (out / "index_constitution_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if normalized_mismatch or len(seed["members"]) != 300 or not m.sum(axis=1).eq(300).all():
        raise ValueError("external seed cross-validation failed; not published")
    dest = c.CSMAR_DIR / "universe_snapshots"
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / "csi300_index_constitution_1.0.1.csv"
    target.write_bytes(SOURCE.read_bytes())
    seed["source_file"] = target.name
    (dest / "000300_2021-10-29.json").write_text(json.dumps(seed, ensure_ascii=False, indent=2), encoding="utf-8")
    # The package erroneously retains 600357 until 2014. Correct only this
    # impossible post-delisting membership, with a separately hashed exchange
    # notice. Do not infer any initial member from later removals.
    notice = ROOT / "external_data/index_constitution/szse_20100106_500337.html"
    if not notice.is_file():
        raise ValueError("official correction notice absent; 2011 seed not published")
    text = notice.read_bytes().decode('utf-8', errors='replace')
    text = re.sub(r'\s+', '', html.unescape(re.sub(r'<[^>]*>', '', text)))
    if '2009年12月29日' not in text or '终止上市' not in text:
        raise ValueError("official correction notice contents not recognized")
    notice_target = dest / notice.name
    notice_target.write_bytes(notice.read_bytes())
    earlier = {**seed, "effective_date": "2011-12-30", "available_date": "2011-12-30",
               "source_query_date": "2011-12-30", "members": sorted(at("2011-12-30") - {"600357"}),
               "supporting_sources": [{"source_file": notice.name,
                   "source_sha256": hashlib.sha256(notice.read_bytes()).hexdigest(),
                   "source_url": "https://www.szse.cn/disclosure/notice/general/t20100106_500337.html"}],
               "corrections": [{"instrument": "600357", "action": "exclude_from_initial_seed",
                   "reason": "exchange confirmed delisting on 2009-12-29; vendor interval incorrectly ends 2014-07-10"}]}
    check_dates = sorted(set(ev.loc[ev.dt.between('2012-01-01', '2023-08-31'), 'dt']) |
                         {pd.Timestamp('2012-01-01'), pd.Timestamp('2021-10-29'), pd.Timestamp('2023-08-31')})
    earlier_mask = replay_membership(check_dates, codes, ev, '000300', earlier)
    overlap_diff = sorted(set(earlier_mask.columns[earlier_mask.loc['2021-10-29']]) ^ set(seed['members']))
    if not earlier_mask.sum(axis=1).eq(300).all() or overlap_diff:
        raise ValueError("corrected earlier seed failed forward replay; not published")
    (dest / '000300_2011-12-30.json').write_text(json.dumps(earlier, ensure_ascii=False, indent=2), encoding='utf-8')
    report['corrected_seed'] = {'effective_date': '2011-12-30', 'members': len(earlier['members']),
        'admitted_for_development': True, 'checked_change_and_anchor_dates': len(check_dates),
        'member_count_min': int(earlier_mask.sum(axis=1).min()),
        'member_count_max': int(earlier_mask.sum(axis=1).max()),
        'overlap_2021_different_codes': overlap_diff, 'corrections': earlier['corrections'],
        'historical_publication_verified': False}
    (out / 'index_constitution_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
