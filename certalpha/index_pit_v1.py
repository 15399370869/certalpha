"""Frozen ten-index EOD research source. Existing frozen universes stay unchanged."""
from dataclasses import replace
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd

from . import csmar_loader as c
from .adjustment_quarantine import prepare_adjustment

BASE = Path(__file__).resolve().parents[2] / "index_pit"
ORIGINAL = BASE / "alignment"
ROOT = BASE / "repair"
PIN = "c1b400502a5d5653e00ffdafee0004be65d357b5d85fd7745130ec472f61dab3"
POOLS = {
    "zz1000": ("000852", "中证1000"), "hs300": ("000300", "沪深300"),
    "a500": ("000510", "中证A500"), "zz500": ("000905", "中证500"),
    "sz50": ("000016", "上证50"), "zz2000": ("932000", "中证2000"),
    "cyb": ("399006", "创业板指"), "kc50": ("000688", "科创50"),
    "zzqz": ("000985", "中证全指"), "zz800": ("000906", "中证800"),
}
PREFIX = "pit_v1:"
PREFIX12 = "pit_v12:"
ROOT12 = BASE / "recovery"
PIN12 = "b1fd7c2ad2dfa50ba770bac4efb3c36bb7788e54e6a4126271fb0fed99209c73"
CORE = ("total_assets", "net_profit", "revenue", "ocf")
EXTRA = {"security_id": ("STK_MKT_DALYR.SecurityID", "string"),
         "security_name": ("STK_MKT_DALYR.ShortName", "string"),
         "limit_up_price": ("TRD_Dalyr.LimitUp", "float64"),
         "limit_down_price": ("TRD_Dalyr.LimitDown", "float64"),
         "listing_paused": ("SPT_LTDSTACHG.Execudt", "bool")}
STATES = ("is_st", "is_star_st", "is_delisting_period", "is_risk_warning")
FIRST = "2012-01-04"
LAST = "2026-09-11"


def checked(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("PIT 输入指纹变化 " + path.name)
    return path


def revision(version):
    if version == "v1.1":
        return PREFIX, ROOT, PIN
    if version == "v1.2":
        return PREFIX12, ROOT12, PIN12
    raise ValueError("未知指数 PIT 数据版本")


def snapshot(version="v1.1"):
    _, folder, pin = revision(version)
    info = json.loads(checked(folder / "snapshot.json", pin).read_text("utf8"))
    if info["schema"] != "index-alignment/" + version or tuple(info["overrides"]) != CORE:
        raise ValueError("不匹配的财务补全版本")
    if version == "v1.2" and info.get("previous_revision") != PIN:
        raise ValueError("不匹配的上一版快照")
    if info["anchor"] != c.csmar_data_anchor():
        raise ValueError("PIT CSMAR 数据锚变化")
    for key, value in info["bindings"].items():
        checked(BASE / key, value)
    return info


def read_roster(code, start, end, info):
    if start > end or start < FIRST or end > LAST:
        raise ValueError(f"五类数据联合窗口为 {FIRST} 至 {LAST}，拒绝截短请求")
    file = code + ".parquet"
    full = pd.read_parquet(checked(BASE / "v1" / file, info["rosters"][file]))
    if start < full.day.iat[0]:
        raise ValueError(f"{code} 在 {full.day.iat[0]} 前没有可用成分")
    t = full[full.day.between(start, end)]
    if t.empty:
        raise ValueError("区间无交易日")
    bad = t[~t.research_ok | t.members.isna()]
    if not bad.empty:
        raise ValueError(f"{code} 成分待核 {bad.day.iat[0]} {bad.issue.iat[0]}，共 {len(bad)} 日")
    expected = [d for d in info["days"] if start <= d <= end]
    if list(t.day) != expected:
        raise ValueError("指数成分日历与源交易日历不一致")
    return t


def security_state(dates, codes, info):
    # Source checks precede loading the master and dated change events.
    for name, h in info["identity"].items():
        checked(c.CSMAR_DIR / name, h)
    days = dates.to_numpy(dtype="datetime64[ns]")
    master = c._load_table("AF_Co")
    changes = c._load_table("SPT_LTDSTACHG")
    life = np.full((len(days), len(codes)), np.datetime64("NaT","ns"), dtype="datetime64[ns]")
    dead = np.zeros(life.shape, bool)
    pause = np.zeros_like(dead)
    lookup = dict(zip(codes, range(len(codes))))
    for row in master.sort_values("Listdt").itertuples():
        j = lookup.get(row.Stkcd)
        if j is not None and pd.notna(row.Listdt):
            ld = np.datetime64(row.Listdt, "ns")
            life[days >= ld, j] = ld
    for row in changes.sort_values("Execudt").itertuples():
        j = lookup.get(row.Stkcd)
        if j is None or pd.isna(row.Execudt):
            continue
        dt = np.datetime64(row.Execudt, "ns")
        mask = (days >= dt) & (life[:, j] <= dt)
        if row.Stkstatac == "终止上市":
            dead[mask, j] = True
        elif row.Stkstatac in ("暂停上市", "正常上市"):
            pause[mask, j] = row.Stkstatac == "暂停上市"
        if pd.isna(row.Annoudt) or row.Annoudt > row.Execudt:
            late = mask if pd.isna(row.Annoudt) else mask & (days < np.datetime64(row.Annoudt))
            life[late, j] = np.datetime64("NaT")
    def frame(x):
        return pd.DataFrame(x, index=dates, columns=codes)
    return {"listing_date": frame(life), "is_listed": frame(~(np.isnat(life) | dead | pause)),
            "is_delisted": frame(dead), "listing_paused": frame(pause)}


def finance(fields, dates, codes, info):
    rows = pd.Index(info["days"]).get_indexer(dates.strftime("%Y-%m-%d"))
    cols = pd.Index(info["codes"]).get_indexer(codes)
    if min(rows.min(), cols.min()) < 0:
        raise ValueError("财务日期或代码轴不完整")
    result = {}
    for k in fields:
        file = k + ".npy"
        root = revision(info["schema"].removeprefix("index-alignment/"))[1]
        folder = root / "core" if k in info["overrides"] else ORIGINAL / "periods"
        path = checked(folder / file, info["finance"][file])
        x = np.load(path, mmap_mode="r", allow_pickle=False)
        result[k] = pd.DataFrame(x[np.ix_(rows, cols)], index=dates, columns=codes)
    return result


def market(dates, codes, info, adjustment):
    pieces = []
    for year in sorted(set(dates.year)):
        file = str(year) + ".parquet"
        path = checked(ORIGINAL / "market" / file, info["market"][file])
        frame = pd.read_parquet(path, filters=[("day", ">=", str(dates[0].date())),
                                               ("day", "<=", str(dates[-1].date()))])
        pieces.append(frame[frame.code.isin(codes)].copy())
    raw = pd.concat(pieces, ignore_index=True)
    raw["dt"] = pd.to_datetime(raw.day)
    raw = prepare_adjustment(raw, dates, codes, adjustment)
    r = dates.get_indexer(raw.dt)
    j = pd.Index(codes).get_indexer(raw.code)
    if (r < 0).any() or (j < 0).any() or raw.duplicated(["day", "code"]).any():
        raise ValueError("行情键不唯一或不在交易日历内")
    def pivot(values, fill=np.nan, dtype=float):
        a = np.full((len(dates), len(codes)), fill, dtype=dtype)
        a[r, j] = values
        return pd.DataFrame(a, index=dates, columns=codes)
    p = {}
    for k in ("has_market_row", "is_suspended", "is_partial_suspension", "state_conflict"):
        p[k] = pivot(raw[k], False, bool)
    for k in STATES:
        p[k] = pivot(raw[k].to_numpy(dtype="float32", na_value=np.nan), dtype="float32")
    p["security_id"] = pivot(raw.SecurityID, None, object)
    p["security_name"] = pivot(raw.ShortName, None, object)
    p["limit_up_price"] = pivot(raw.LimitUp)
    p["limit_down_price"] = pivot(raw.LimitDown)
    if adjustment == "raw":
        ratio = pd.Series(1.0, index=raw.index).where(raw.Clsprc > 0)
    elif adjustment in ("csmar_total_return", "csmar_price_return"):
        ratio = raw["Adjprcwd" if adjustment == "csmar_total_return" else "Adjprcnd"].div(raw.Clsprc.where(raw.Clsprc > 0))
    else:
        raise ValueError("未知复权口径")
    p["adjustment_factor"] = pivot(ratio.where(raw.has_market_row))
    for k, src in zip(("open","high","low","close"), ("Opnprc","Hiprc","Loprc","Clsprc")):
        p[k] = pivot(raw[src] * ratio)
    for k, src in zip(("volume","amount","market_type","total_mv","float_mv"),
                      ("Dnshrtrd","Dnvaltrd","Markettype","Dsmvtll","Dsmvosd")):
        p[k] = pivot(pd.to_numeric(raw[src], errors="coerce"))
    limit = pd.to_numeric(raw.LimitStatus, errors="coerce")
    p["limit_status_known"] = pivot(limit.isin([-1,0,1]), False, bool)
    for side, val in (("up",1),("down",-1)):
        p["is_limit_"+side] = pivot(limit.eq(val), False, bool)
        p["is_one_price_limit_"+side] = pivot(limit.eq(val) & raw.Hiprc.eq(raw.Loprc), False, bool)
    p["limit_conflict"] = pd.DataFrame(False, index=dates, columns=codes)
    for day, ticker in info["limit_conflicts"]:
        if ticker in p["limit_conflict"].columns and pd.Timestamp(day) in dates:
            p["limit_conflict"].at[pd.Timestamp(day), ticker] = True
    p.update(security_state(dates, codes, info))
    return p

def quality(p):
    valid = p["has_market_row"].copy()
    for k in ("open","high","low","close","volume","amount","adjustment_factor"):
        valid &= np.isfinite(p[k]) & p[k].gt(0)
    valid &= p["high"].ge(p["open"]) & p["high"].ge(p["close"]) & p["high"].ge(p["low"])
    valid &= p["low"].le(p["open"]) & p["low"].le(p["close"])
    suspended = p["is_suspended"]
    return {
        "missing_market": ~p["has_market_row"] & ~suspended,
        "invalid_bar": p["has_market_row"] & ~valid,
        "suspended": suspended, "partial": p["is_partial_suspension"],
        "suspension_conflict": suspended & p["has_market_row"],
        "identity_unknown": ~p["is_listed"] | (~suspended & p["security_id"].isna()),
        "st_unknown": p["is_st"].isna() | p["state_conflict"],
        "limit_conflict": p["limit_conflict"],
        "limit_unknown": ~suspended & ~p["limit_status_known"],
        "one_price_up": p["is_one_price_limit_up"], "one_price_down": p["is_one_price_limit_down"],
        "financial_missing": ~np.logical_and.reduce([np.isfinite(p[k]) for k in CORE]),
    }


def get_versioned(requested, universe, start, end, asof_rule, adjustment, availability_lag):
    from .pit_data import FIELD_CONTRACTS, PITPanel, FieldContract, _lag_for, contract_hash
    registry = FIELD_CONTRACTS.copy()
    for name, (raw, dtype) in EXTRA.items():
        registry[name] = FieldContract(name, "market_close", "trading_day", "none",
            "无对应源记录则未知", "CSMAR", "日终可用，盘前滞后一交易日",
            "frozen_v1", raw, "原始未复权限价及当日身份，暂停上市按生效日", dtype)
    if set(requested) - registry.keys():
        raise KeyError("未登记 PIT 字段")
    version = "v1.2" if universe.startswith(PREFIX12) else "v1.1"
    prefix, folder, pin = revision(version)
    key = universe.removeprefix(prefix)
    if key not in POOLS:
        raise ValueError("未知 PIT 指数")
    code, label = POOLS[key]
    info = snapshot(version)
    lo, hi = str(pd.Timestamp(start).date()), str(pd.Timestamp(end).date())
    t = read_roster(code, lo, hi, info)
    dates = pd.DatetimeIndex(t.day, name=None).as_unit("ns").rename(None)
    codes = sorted({v for x in t.members for v in x})
    member = np.zeros((len(t), len(codes)), dtype=bool)
    ix = {k:j for j,k in enumerate(codes)}
    for row, xs in enumerate(t.members):
        member[row, [ix[x] for x in xs]] = True
    p = market(dates, codes, info, adjustment)
    p["universe_member"] = pd.DataFrame(member, index=dates, columns=codes)
    if p["limit_conflict"].to_numpy().any() or p["state_conflict"].to_numpy().any():
        raise ValueError("所选证券区间存在已隔离的限价或风险状态冲突")
    fin = set(CORE) | {k for k in requested if k+".npy" in info["finance"]}
    p.update(finance(fin, dates, codes, info))
    q = quality(p)
    blocked = np.logical_or.reduce([np.asarray(x) for k,x in q.items() if k != "financial_missing"])
    p["is_tradable"] = p["universe_member"] & ~blocked & p["is_risk_warning"].eq(0)
    missing = set(requested)-p.keys()
    if missing:
        raise ValueError("未纳入十指数快照的字段 "+str(sorted(missing)))
    metrics = {k:(np.asarray(x) & member).sum(1).tolist() for k,x in q.items()}
    daily = []
    for i,d in enumerate(t.day):
        n = int(member[i].sum())
        daily.append(dict(date=d, panel_members=n, expected_members=n, reconstructed_members=n,
                          membership_complete=True, missing_panel_codes=[], **{k:v[i] for k,v in metrics.items()}))
    coverage = dict(status="COMPLETE_RECONSTRUCTED", membership_complete=True,
        historical_publication_verified=False, all_fields_pit_certified=False,
        index_code=code, daily=daily, snapshot_sha256=pin, seed=info["seed"][code],
        market_columns_missing_for_entire_query=sorted(set(codes)-set(p["has_market_row"].columns[p["has_market_row"].any()])))
    contracts = {k:registry[k] for k in requested}
    if "universe_member" in contracts:
        contracts["universe_member"] = replace(contracts["universe_member"], available_at="market_close",
            same_day_use="日终可用，盘前滞后一交易日", source="index_pit/v1",
            raw_lineage="IDX_Chgsmp + dated rulings + CSI800 union", cleaning_lineage="verified daily sets, blocked gaps")
    if "is_tradable" in contracts:
        contracts["is_tradable"] = replace(contracts["is_tradable"], cleaning_lineage="完整日行情、证券身份、非停牌、非风险警示、限价状态已知且非一字板")
    for k in requested:
        if k in CORE:
            extra = " + CNINFO" if version == "v1.2" else ""
            contracts[k] = replace(contracts[k], source="CSMAR + Eastmoney" + extra,
                revision_policy=info["schema"] + (" independent filing verification" if extra else " per-report quarantine"),
                raw_lineage=contracts[k].raw_lineage + " | IAR_Rept, Eastmoney dated statements" + extra,
                cleaning_lineage=f"v1 values preserved, dated additions in {folder.name}/core/{k}_additions.parquet")
        if k in STATES or k in ("is_suspended","is_partial_suspension","is_listed","is_delisted","listing_date"):
            contracts[k] = replace(contracts[k], available_at="market_close", same_day_use="日终证据，盘前滞后一交易日")
    lag = {k:_lag_for(k,contracts[k],asof_rule,availability_lag) for k in requested}
    for k in set(requested) & set(STATES):
        p[k] = p[k].astype("boolean")
    data = pd.concat([p[k].shift(lag[k]) if lag[k] else p[k] for k in requested],axis=1,keys=requested)
    data.columns.names = ["field","code"]
    if "universe_member" in lag and lag["universe_member"]:
        coverage.update(status="LAGGED_SIGNAL_ONLY", membership_complete=False)
    data.attrs["universe_coverage"] = coverage
    payload = dict(universe=universe,start=lo,end=hi,fields=list(requested),asof_rule=asof_rule,
                   lag=lag,adjustment=adjustment,source_sha256=pin,base_contract=contract_hash(),
                   reader_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    metadata = dict(query=payload,query_hash=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest(),
                    source=("CSMAR + Eastmoney + CNINFO + index_pit/v1.2" if version == "v1.2" else "CSMAR + Eastmoney + index_pit/v1.1"),source_manifest_anchor=pin,
                    trading_calendar=dict(first=daily[0]["date"],last=daily[-1]["date"],rows=len(t)),
                    universe_type="point_in_time", universe_index_code=code,universe_coverage=coverage,
                    finance=dict(fields=sorted(fin), version=info["schema"],
                                 core_fields=list(CORE), parent_sha256=info["parent"],
                                 quarantine_policy="core: rejected reports and dependencies, other fields: v1",
                                 quarantined_codes=sorted(set(codes)&set(info["quarantine"])) if fin-set(CORE) else [],
                                 original_quarantine_codes=sorted(set(codes)&set(info["quarantine"]))),
                    adjustment={"mode":adjustment},effective_start=daily[0]["date"],requested_start=lo,
                    known_limits=["日终研究数据，实际公告时刻未经验证","缺失财务指标保持空值","严格交易仍须另验开盘与结算数据"])
    if version == "v1.2":
        metadata["finance"].update(previous_revision=info["previous_revision"],
            quarantine_policy="Rejected CSMAR reports excluded. Independent original filing required for the same period. Other fields retain v1.")
    lineage = {k:dict(raw=v.raw_lineage,clean=v.cleaning_lineage,availability=v.available_at,
                      applied_trading_session_lag=lag[k],source_manifest_anchor=pin) for k,v in contracts.items()}
    return PITPanel(data, contracts, metadata, lineage)


def inspect_panel(body):
    from .pit_data import get_panel
    from .portfolio_execution import REQUIRED_FIELDS
    start,end = map(pd.Timestamp,(body["start"],body["end"]))
    if pd.isna(start) or pd.isna(end) or start > end or (end-start).days > 31:
        raise ValueError("只读日检区间须为 1 至 32 个自然日")
    fields = sorted(REQUIRED_FIELDS | set(CORE) | set(EXTRA) | {"limit_status_known","is_partial_suspension","is_tradable"})
    prefix, _, pin = revision(body.get("pit_source","v1.1"))
    result = get_panel(fields,prefix+body["universe"],start,end,asof_rule="after_close")
    meta = result.metadata
    return dict(index=meta["universe_index_code"],query_hash=meta["query_hash"],snapshot_sha256=pin,
                fields=fields,days=meta["universe_coverage"]["daily"],finance=meta["finance"],
                status="READ_OK",execution_certified=False)




