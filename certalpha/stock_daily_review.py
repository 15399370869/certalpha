"""Read-only stock review from the published daily archive and local CSMAR tables."""
import json
import re
import sqlite3
import zlib
from contextlib import closing
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]

def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

@lru_cache(maxsize=3)
def archive(run):
    return load(run / "dashboard.json")["stocks"]

def resolve(token, stocks):
    token = token.strip().upper()
    if not token or len(token) > 40:
        raise ValueError("请输入股票简称或六位代码")
    matches = [s for s in stocks if token in (s["name"].upper(), s["code"], s["code"].split(".")[0])]
    if len(matches) != 1:
        candidates = [f'{s["name"]} {s["code"]}' for s in stocks if token in s["name"].upper()][:6]
        raise ValueError("请使用完整简称或代码。" + ("可能的标的有 " + "、".join(candidates) if candidates else "当前日线归档未收录该标的。"))
    return matches[0]

def source_rows(root, table, key, code, columns, year, years=3):
    frames = []
    for p in sorted((root/"data_csmar"/table).glob("*.parquet")):
        if not p.name[:4].isdigit() or not year-years <= int(p.name[:4]) <= year:
            continue
        kind = pq.read_schema(p).field(key).type
        value = code if pa.types.is_string(kind) or pa.types.is_large_string(kind) else int(code)
        frames.append(pd.read_parquet(p, columns=columns, filters=[(key,"=",value)]))
    return pd.concat(frames, ignore_index=True).drop_duplicates() if frames else pd.DataFrame(columns=columns)

def num(x, scale=1, digits=2):
    try:
        x=float(x)/scale
        return f"{x:,.{digits}f}" if np.isfinite(x) else "—"
    except (TypeError,ValueError):
        return "—"

def dated(frame, key, cutoff):
    out=frame.copy()
    out[key]=pd.to_datetime(out[key],errors="coerce").dt.strftime("%Y-%m-%d")
    return out[out[key].le(cutoff)].sort_values(key)

def archive_prices(run, code, cutoff):
    """Rebase a single security at the requested close, retaining actual traded prices."""
    from .full_market import adjust_history, FIELDS, EVENT_FIELDS
    day = pd.Timestamp(cutoff, tz="Asia/Shanghai")
    end = int(day.timestamp()*1000)
    raw = pd.read_parquet(run/"market_history.parquet",
        columns=["date_ms","currency","interval","adjusted",*FIELDS],
        filters=[("thscode","=",code),("date_ms","<=",end)])
    raw = raw.drop_duplicates().sort_values("date_ms")
    if raw.empty:
        raise ValueError("指定区间没有本地未复权日线。")
    if (raw.date_ms.duplicated().any() or
            not (raw.currency.eq("CNY") & raw.interval.eq("1d") & raw.adjusted.eq("none")).all()):
        raise ValueError("日线日期或价格口径不一致。")
    values=raw[FIELDS].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values[:,:4]<=0).any() or (values[:,4:]<0).any():
        raise ValueError("归档价格或成交数据无效。")
    events=pd.read_parquet(run/"adjustment-factors.parquet",
        columns=["ex_date_ms",*EVENT_FIELDS],
        filters=[("thscode","=",code),("ex_date_ms","<=",end)]).drop_duplicates()
    if events.ex_date_ms.duplicated().any():
        raise ValueError("同日复权事件冲突，无法核算历史收益。")
    adj=adjust_history(raw,events)
    days=pd.to_datetime(raw.date_ms,unit="ms",utc=True).dt.tz_convert("Asia/Shanghai").dt.strftime("%Y-%m-%d")
    if days.duplicated().any():
        raise ValueError("同一交易日存在多条记录。")
    return [dict(date=d,close=float(c),raw_close=float(row.close_price),
                 volume=float(row.volume),amount=float(row.turnover))
            for d,c,row in zip(days,adj.close_price,raw.itertuples())]


def review(token, root=ROOT):
    base=root/"certalpha_runs/market_tools"
    ref=load(base/"active.json")["run_id"]
    run=base/"runs"/ref
    stock=resolve(token,archive(run))
    full=stock["code"]; code=full.split(".")[0]; day=stock["date"]
    with closing(sqlite3.connect((run/"charts.sqlite3").as_uri()+"?mode=ro",uri=True)) as db:
        payload=db.execute("select payload from charts where code=?",(full,)).fetchone()
    if not payload: raise ValueError("该标的尚无归档日线")
    bars=json.loads(zlib.decompress(payload[0]))
    if not bars or bars[-1]["date"]!=day or sorted(set(b["date"] for b in bars)) != [b["date"] for b in bars]:
        raise ValueError("日线日期与发布记录不一致")
    d=pd.DataFrame(bars); c=d.close; last=bars[-1]; year=int(day[:4])
    sections=[]
    def add(title, source, rows):
        sections.append(dict(title=title,source=source,rows=rows))
    basis=stock['source']
    add("行情与区间表现",f"{basis} · {day}",[
        ["开 / 高 / 低 / 收（元）"," / ".join(num(last[k]) for k in ("open","high","low","close"))],
        ["成交额 / 成交量",f"{num(last['amount'],1e8)} 亿元 / {num(last['volume'],1e4)} 万股"]]+
        [[f"{w} 个交易观测日（{bars[-1-w]['date']} 至 {day}）",num(100*(c.iloc[-1]/c.iloc[-1-w]-1))+"%"] for w in (1,5,20,60) if len(c)>w])
    ma=c.rolling(20).mean().iloc[-1]; dev=c.rolling(20).std(ddof=0).iloc[-1]
    tech=[[f"MA{n}",num(c.rolling(n).mean().iloc[-1])] for n in (5,20,60)]
    diff=c.diff()
    for n in (6,14):
        up=diff.clip(lower=0).ewm(alpha=1/n,adjust=False,min_periods=n).mean().iloc[-1]
        down=(-diff.clip(upper=0)).ewm(alpha=1/n,adjust=False,min_periods=n).mean().iloc[-1]
        tech.append([f"RSI{n}（指数平滑）",num(100*up/(up+down)) if up+down>0 else "—"])
    add("技术面",basis+" · "+day,tech+[["MACD 柱（12/26/9）",num(last["macd"])],["布林带（20 日，上 / 下轨）",num(ma+2*dev)+" / "+num(ma-2*dev)]])
    def read(t,k,cols,years=3): return source_rows(root,t,k,code,cols,year,years)
    f=dated(read("CHN_Stkmt_ddetails","Stockcode",["Mtdate","Financeamount","Financerepay","Financebalance","SecurityTypeID"],1),"Mtdate",day)
    f=f[f.SecurityTypeID.eq("S0101")]
    fl=[]; fd=""
    if len(f):
        v=f.iloc[-1];fd=v.Mtdate
        fl=[["融资余额（亿元）",num(v.Financebalance,1e8)],["当日融资买入减偿还（万元）",num(v.Financeamount-v.Financerepay,1e4)]]
    def freshness(source, available):
        if not available: return source+" · 无可核实日期"
        return source+" "+available+(f" · 早于行情日 {day}，仅作历史参考" if available<day else "")
    add("资金面",freshness("CSMAR 两融明细",fd),fl+[["主力净流入 / 机构持仓","缺少对应来源，无法判断"]])
    pre=read("FIN_PreDisclosure","Stkcd",["Accper","Actudt"]).groupby("Accper").Actudt.min()
    fs=read("FS_Comins","Stkcd",["Accper","DeclareDate","IfCorrect","Typrep","B001100000","B002000101"])
    fs=fs[fs.Typrep.eq("A")].copy()
    fs["披露"]=pd.to_datetime(fs.DeclareDate,errors="coerce").fillna(pd.to_datetime(fs.Accper.map(pre),errors="coerce").where(pd.to_numeric(fs.IfCorrect,errors="coerce").eq(0)))
    fs=dated(fs,"披露",day);fs=fs[fs.Accper.le(fs["披露"])].sort_values(["Accper","披露","IfCorrect"]).drop_duplicates("Accper",keep="last").set_index("Accper")
    fin=[]
    for period,v in fs.tail(3).iloc[::-1].iterrows():
        prior=str(int(period[:4])-1)+period[4:]
        for k,label in [("B001100000","营业总收入"),("B002000101","归母净利润")]:
            y=fs.at[prior,k] if prior in fs.index else np.nan
            growth="，同比 "+num(100*(v[k]/y-1))+"%" if pd.notna(y) and y>0 and pd.notna(v[k]) else ""
            fin.append([period+" "+label,num(v[k],1e8)+" 亿元"+growth+"，披露 "+v["披露"]])
    add("基本面","CSMAR 合并利润表、实际披露日 · 报告期累计",fin or [["财报","无可核实披露日期的记录"]])
    val=dated(read("STK_MKT_DALYR","Symbol",["TradingDate","PE","PB"],2),"TradingDate",day)
    vv=[]; vd=""
    if len(val):
        v=val.iloc[-1]; vd=v.TradingDate
        vv=[["静态市盈率（倍）",num(v.PE)],["市净率（倍）",num(v.PB)]]
        h=val[val.TradingDate.gt((pd.Timestamp(vd)-pd.DateOffset(years=1)).strftime("%Y-%m-%d"))].PE.dropna()
        if len(h)>=200 and pd.notna(v.PE): vv.append(["静态 PE 近一年历史分位",num(100*h.le(v.PE).mean())+"%"])
    add("估值",freshness("CSMAR 日估值",vd),vv or [["估值","无有效记录"]])
    news=[];dbpath=root/"certalpha_runs/decision_reports/disclosures.sqlite3"
    if dbpath.exists():
        with closing(sqlite3.connect(dbpath.as_uri()+"?mode=ro",uri=True)) as db:
            news=list(db.execute("select published_day,title from announcements where stock=? and published_day<=? and datetime(first_seen)<=datetime(?) order by published_day desc,id desc limit 5",(code,day,load(run/"receipt.json")["finished_at"])))
    add("公告与事件","本地公告归档 · 截至 "+day,news or [["覆盖情况","归档无匹配记录"]])
    dd=(c.tail(60)/c.tail(60).cummax()-1).min()
    add("风险与数据边界","按已归档交易日计算",[["近 60 个观测日内最大回撤",num(100*dd)+"%" if len(c)>=60 else "样本不足"],["时效","日线不含盘中变化。融资和估值有各自的截止日。"]])
    summary=f"{stock['name']}（{code}）最近归档收盘 {num(c.iloc[-1])} 元（{day}）。"
    if np.isfinite(ma): summary+=f"收盘{'高于' if c.iloc[-1]>ma else '等于' if c.iloc[-1]==ma else '低于'} 20 日均线 {num(ma)} 元。"
    if len(c)>60:
        a,b=100*(c.iloc[-1]/c.iloc[-6]-1),100*(c.iloc[-1]/c.iloc[-61]-1)
        summary+=f"近 5 日变动 {a:+.2f}%，近 60 日变动 {b:+.2f}%。"
        if a*b<0: summary+="短期与中期方向相反。"
    if len(fs):
        period=fs.index[-1]
        prev=str(int(period[:4])-1)+period[4:]
        if prev in fs.index:
            lines=[]
            for k,lab in (("B001100000","营收"),("B002000101","归母净利润")):
                x,y=fs.at[period,k],fs.at[prev,k]
                if pd.notna(x) and pd.notna(y) and y>0: lines.append(f"{lab}同比{(x/y-1)*100:+.2f}%")
            if lines: summary+="本地最新财报（报告期 "+period+"，披露 "+str(fs.iloc[-1]["披露"])+"）显示"+"、".join(lines)+"。"
    if fd and fd<day: summary+=f"两融记录截至 {fd}，仅作历史参考。"
    if vd and vd<day: summary+=f"估值记录截至 {vd}，无法据此判断 {day} 的估值水平。"
    return dict(name=stock["name"],code=full,date=day,run=ref,
                as_of=(load(run/"receipt.json").get("finished_at") if (run/"receipt.json").is_file() else None),
                summary=summary,sections=sections,
                price_source=basis,
                chart=[{k:b[k] for k in ("date","close","volume","amount") if k in b} for b in bars])

