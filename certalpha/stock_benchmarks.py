"""Read-only comparisons from the stock's own market archive and dated P0218 records."""
import json
import re
from hashlib import sha256

import numpy as np
import pandas as pd

INDEX = {"沪深300":"000300.SH", "中证500":"000905.SH", "中证1000":"000852.SH",
         "上证指数":"000001.SH","创业板指":"399006.SZ"}
REQUEST = re.compile(r"基准|超额|相对收益|大盘|行业|同行|同业|跑赢|跑输|指数|沪深\s*300|中证\s*(?:500|1000)|创业板指")
FIELDS = ["dividend_per_share","per_share_bonus","allotment_ratio","allotment_price"]


def requested(q):
    return bool(REQUEST.search(q))


def _read(path, manifest):
    b=path.read_bytes()
    if sha256(b).hexdigest()!=manifest[path.name]:
        raise ValueError("行情文件指纹不符")
    return json.loads(b)


def _bars(run, manifest, code, dates):
    for path in sorted(run.glob("raw_*.json")):
        rec=_read(path,manifest)
        req=rec["request"]
        if req["tool"]!="get_a_share_index_prices_historical" or req["arguments"].get("thscode")!=code:
            continue
        body=rec["response"]
        if "content" in body:
            body=json.loads(body["content"][0]["text"])
        data=body["data"]
        if (body["code"]!=0 or data.get("thscode")!=code or data.get("interval")!="1d"
                or data.get("adjust") is not None):
            raise ValueError("指数或口径不匹配")
        df=pd.DataFrame(data["item"])
        ix=pd.to_datetime(df.date_ms,unit="ms",utc=True).dt.tz_convert("Asia/Shanghai").dt.strftime("%Y-%m-%d")
        values=pd.Series(df.close_price.to_numpy(float),index=ix).sort_index().loc[dates[0]:dates[-1]]
        if list(values.index)!=dates or not np.isfinite(values).all() or (values<=0).any():
            raise ValueError("指数与个股交易日未完整对齐")
        return values.to_numpy()/values.iloc[0],manifest[path.name]
    raise ValueError("该批归档未包含此指数")


def _membership(root, symbol, dates):
    if dates[0] < "2021-07-31":
        raise ValueError("早于申万2021行业分类可用期")
    files=sorted((root/"STK_INDUSTRYCLASS").glob("*.parquet"))
    if not files:
        raise ValueError("缺少行业档案")
    attrs=["Symbol","ImplementDate","IndustryCode"]
    records=pd.concat([pd.read_parquet(f,columns=attrs,filters=[("IndustryClassificationID","=","P0218"),
                    ("ImplementDate","<=",dates[-1])]) for f in files], ignore_index=True)
    records["group"]=records.IndustryCode.astype("string").str.extract(r"^(\d{2})\d{4}$")[0]
    if records.empty or records.groupby(["Symbol","ImplementDate"]).group.nunique(dropna=False).gt(1).any():
        raise ValueError("申万行业记录缺失或冲突")
    codes=records.pivot_table(index="ImplementDate",columns="Symbol",values="group",aggfunc="first")
    if records.group.isna().any():
        raise ValueError("申万行业编码不完整")
    # Only information in force at the previous close determines the day's peer group.
    codes=codes.reindex(codes.index.union(pd.Index(dates[:-1]))).sort_index().ffill().loc[dates[:-1]]
    if symbol not in codes or codes[symbol].isna().any():
        raise ValueError("该股缺少生效行业记录")
    mask=codes.eq(codes[symbol],axis=0).drop(columns=symbol).fillna(False)
    mask=mask.loc[:,mask.any(axis=0)]
    return mask, list(dict.fromkeys(codes[symbol])), str(records.ImplementDate.max())


def _peer_series(run, manifest, root, symbol, dates):
    mask, groups, last = _membership(root, symbol, dates)
    # Read actual daily closes. Never fill a suspension or import an event after the cutoff.
    assets=[s+(".SH" if s.startswith("6") else ".SZ" if s.startswith(("0","3")) else ".BJ") for s in mask]
    ms=[int(pd.Timestamp(d,tz="Asia/Shanghai").timestamp()*1000) for d in dates]
    def source(name, field, cols):
        p=run/name
        from .evidence_units import sha256_file
        if sha256_file(str(p))!=manifest[name]:
            raise ValueError("行业行情指纹不符")
        return pd.read_parquet(p,columns=["thscode",field,*cols],filters=[
            ("thscode","in",assets),(field,">=",ms[0]),(field,"<=",ms[-1])]).drop_duplicates()
    raw=source("market_history.parquet","date_ms",["close_price","currency","interval","adjusted"])
    if raw.empty or not (raw.currency.eq("CNY") & raw.interval.eq("1d") & raw.adjusted.eq("none")).all():
        raise ValueError("同行价格口径有误")
    # Check the actual panel calendar independently of the index archive.
    if set(raw.date_ms)!=set(ms):
        raise ValueError("个股与行业交易日历不一致")
    prices=raw.pivot(index="date_ms",columns="thscode",values="close_price").reindex(index=ms,columns=assets)
    if (prices<=0).any().any() or np.isinf(prices.to_numpy(float)).any():
        raise ValueError("同行收盘价无效")
    denominator=prices.shift(1)
    events=source("adjustment-factors.parquet","ex_date_ms",FIELDS)
    if events.duplicated(["thscode","ex_date_ms"]).any():
        raise ValueError("同行复权事件冲突")
    for row in events.itertuples():
        d,s=row.ex_date_ms,row.thscode
        if d not in denominator.index:
            raise ValueError("复权事件日无法对应交易日")
        if pd.isna(denominator.at[d,s]):
            continue
        cash,bonus,rights,price=[float(getattr(row,f)) for f in FIELDS]
        if not np.isfinite([cash,bonus,rights,price]).all() or 1+bonus+rights<=0:
            raise ValueError("同行复权事件无效")
        value=(denominator.at[d,s]-cash+rights*price)/(1+bonus+rights)
        if value<=0:
            raise ValueError("同行除权价无效")
        denominator.at[d,s]=value
    ret=(prices/denominator-1).iloc[1:].where(mask.to_numpy(bool))
    counts=ret.count(axis=1)
    if counts.min()<5:
        raise ValueError("某日不足5家可比同行")
    return np.r_[1.,(1+ret.mean(axis=1)).cumprod().to_numpy()],dict(
        groups=groups, last=last, min=int(counts.min()), max=int(counts.max()),
        coverage=float((counts.to_numpy()/mask.sum(axis=1).to_numpy()).min()),
        membership_hash=sha256(mask.to_csv().encode()).hexdigest())


def compare(report, question, points, prior, root):
    if not prior:
        return "缺少期初基准收盘，无法计算同期超额。",None
    run=root/"certalpha_runs/market_tools/runs"/report["run"]
    try:
        manifest=json.loads((run/"manifest.json").read_bytes())
    except (KeyError,ValueError,OSError):
        return "缺少可核验的同期行情归档。",None
    seq=[prior,*points]
    dates=[v["date"] for v in seq]
    if dates!=sorted(set(dates)):
        return "交易日期不完整，无法计算超额。",None
    own=np.array([float(v["close"]) for v in seq])/float(prior["close"])
    selected=[name for name in INDEX if name in re.sub(r"\s+","",question)]
    other=re.search(r"上证50|中证(?:A?5000|A500|2000|800)|科创|北证|深证|红利|恒生|纳斯达克|标普|道琼斯|沪深300全收益|\d{6}\.(?:SH|SZ)指数",question,re.I)
    if other and "沪深300全收益" in question:
        selected=[label for label in selected if label!="沪深300"]
    if not selected and not other:
        selected=["沪深300"]
    lines=[f"同期比较以 {dates[0]} 收盘为基准，个股 {own[-1]-1:+.2%}。超额为区间累计收益率之差。"]
    if other:
        lines.append("指定的其他指数没有同口径归档，不替换为默认指数。")
    plots={"个股":own}
    sources={}
    def add(label,path,proof):
        if len(path)!=len(seq) or not np.isfinite(path).all() or (path<=0).any():
            raise ValueError("收益序列不完整")
        plots[label]=path
        sources[label]=proof
        lines.append(f"{label} {path[-1]-1:+.2%}，个股超额 {(own[-1]-path[-1])*100:+.2f} 个百分点。")
    errors=(KeyError,TypeError,ValueError,OSError,ArithmeticError,IndexError,AttributeError)
    for label in selected:
        try:
            values,digest=_bars(run,manifest,INDEX[label],dates)
            add(label,values,dict(code=INDEX[label],sha256=digest))
        except errors:
            lines.append(label+" 同期日线缺失、口径或交易日不符，超额证据不足。")
    if len(plots)>1:
        lines.append("个股采用截止日前复权，指数采用价格指数，分红口径有差异。")
    try:
        values,info=_peer_series(run,manifest,root/"data_csmar",report["code"].split(".")[0],dates)
        add("同行等权",values,info)
        lines.append(f"申万一级（{'→'.join(info['groups'])}），按前一交易日分类，剔除本股后逐日等权。"
                     f"每天 {info['min']}–{info['max']} 家具备相邻两日价格，最低覆盖 {info['coverage']:.1%}。"
                     f"分类样本末条生效日 {info['last']}，采用最后已知分类，可能遗漏后续变更。"
                     "行业基准为归档内可用同行组合，未计交易费用。")
    except errors:
        lines.append("行业基准证据不足，未计算行业超额。")
    if len(plots)==1:
        return "\n".join(lines),None
    chart=dict(kind="line",title=report["name"]+" · 同期累计收益率（%）",
               columns=["日期",*plots],rows=[[d,*[float((v[i]-1)*100) for v in plots.values()]] for i,d in enumerate(dates)],
               source=f"日频归档 {report['run']} · {dates[0]} 至 {dates[-1]} · 含基准日，行业为可用同行等权")
    return "\n".join(lines),dict(chart=chart,proof=sources)
