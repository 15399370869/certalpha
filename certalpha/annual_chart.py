"""Read-only annual disclosure evidence for the daily chart. Dates are Shanghai dates."""
from datetime import date, timedelta
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

import pandas as pd
import requests

BASE = Path(__file__).resolve().parents[1]
STATIC = "https://static.cninfo.com.cn/"
HEADERS = {"Referer": "https://www.cninfo.com.cn/", "User-Agent": "CertAlpha annual report research/1.0"}


def actual_report(root, code, cutoff):
    if not re.fullmatch(r"[0-9]{6}", code):
        raise ValueError("仅支持六位 A 股股票代码")
    day = date.fromisoformat(cutoff)
    if day > date.today():
        raise ValueError("分析日不可晚于今天")
    directory = Path(root) / "data_csmar/FIN_PreDisclosure"
    frames = []
    for year in (day.year - 1, day.year):
        for path in sorted(directory.glob(f"{year}_p*.parquet")):
            frames.append(pd.read_parquet(path, columns=["Stkcd","Stknme","Accper","Actudt"],
                                         filters=[("Stkcd","=",code)]))
    if not frames:
        return None
    df = pd.concat(frames).dropna(subset=["Actudt","Accper"]).drop_duplicates()
    df = df[df.Accper.str.endswith("-12-31") & (df.Actudt <= cutoff) & (df.Accper < df.Actudt)]
    if df.empty:
        return None
    rows = df[df.Accper == df.Accper.max()]
    if rows.Actudt.nunique() != 1:
        raise ValueError("年报实际披露日期记录冲突")
    r = rows.iloc[-1]
    return dict(code=code, name=r.Stknme, period=r.Accper, day=r.Actudt, precision="date",
                calendarSource="CSMAR FIN_PreDisclosure.Actudt")


def report_excerpt(blob, code, year):
    import pymupdf
    with pymupdf.open(stream=blob, filetype="pdf") as doc:
        def compact(s):
            return re.sub(r"\s+", "", s)
        cover = compact(doc[0].get_text())
        if code not in cover or f"{year}年年度报告" not in cover:
            raise ValueError("年报原件主体或报告期不匹配")
        for page in list(range(7, min(65, len(doc)))) + list(range(1, min(7, len(doc)))):
            lines = doc[page].get_text(sort=True).splitlines()
            for i, line in enumerate(lines):
                if not re.search("营业总?收入|归属于.*净利润", compact(line)):
                    continue
                # Cite a contiguous narrative sentence, never infer column associations.
                candidate = compact("".join(lines[i:i+4])).split("。")[0]
                if (14 <= len(candidate) <= 220 and re.search(r"公司|报告期", candidate[:30])
                        and re.search(r"\d[\d,.]*万元|\d[\d,.]*亿元", candidate)
                        and "。" in compact("".join(lines[i:i+4]))):
                    return {"page":page+1, "quote":candidate+"。", "sha256":hashlib.sha256(blob).hexdigest()}
    raise ValueError("未找到可逐页核对的经营段落")


@lru_cache(maxsize=64)
def online_citation(code, name, year, day):
    r = requests.post("https://www.cninfo.com.cn/new/hisAnnouncement/query",
        data={"pageNum":1,"pageSize":30,"column":"sse" if code[0]=="6" else "szse",
              "tabName":"fulltext","searchkey":name,"category":"category_ndbg_szsh",
              "seDate":f"{day}~{day}"}, headers=HEADERS,timeout=(3,8))
    r.raise_for_status()
    records = r.json().get("announcements") or []
    paths = {x.get("adjunctUrl","") for x in records if x.get("secCode")==code
             and re.sub(r"<[^>]*>|\s","",x.get("announcementTitle","")).endswith(f"{year}年年度报告")}
    if len(paths)!=1:
        raise ValueError("未匹配唯一年报全文")
    path = paths.pop()
    if not re.fullmatch(r"finalpage/"+re.escape(day)+r"/[0-9]+\.[pP][dD][fF]",path):
        raise ValueError("年报原件日期或路径不匹配")
    url = STATIC+path
    with requests.get(url,headers=HEADERS,timeout=(3,12),stream=True,allow_redirects=False) as pdf:
        pdf.raise_for_status()
        buf=bytearray()
        for block in pdf.iter_content(65536):
            buf.extend(block)
            if len(buf)>32*1024*1024:
                raise ValueError("年报超过读取上限")
    return dict(**report_excerpt(bytes(buf),code,year),url=url)


def history(root, report):
    from .market_tools import analyze
    day=date.fromisoformat(report["day"])
    lo=(day-timedelta(days=140)).isoformat()
    hi=(day+timedelta(days=21)).isoformat()
    fields={"Opnprc":"open_price","Hiprc":"high_price","Loprc":"low_price","Clsprc":"close_price",
            "Dnshrtrd":"volume","Dnvaltrd":"turnover","Trddt":"date"}
    frames=[]
    for year in range(int(lo[:4]),int(hi[:4])+1):
        for p in sorted((Path(root)/"data_csmar/TRD_Dalyr").glob(f"{year}_*.parquet")):
            frames.append(pd.read_parquet(p,columns=list(fields),
                filters=[("Stkcd","=",report["code"]),("Trddt",">=",lo),("Trddt","<=",hi)]))
    if not frames:
        raise ValueError("无该年报窗口的日线")
    df=pd.concat(frames).rename(columns=fields).drop_duplicates().sort_values("date")
    if df.empty or df.date.duplicated().any():
        raise ValueError("年报窗口行情缺失或存在冲突")
    _, rows=analyze(df,report["code"],report["name"],"CSMAR 原始不复权日线",allow_warmup=True)
    return [r for r in rows if r["date"]>=(day-timedelta(days=21)).isoformat()]


def lookup(root, code, end, window=False):
    report=actual_report(root,code,end)
    if report is None:
        return {"report":None,"note":"截至所选日期没有可核实的实际年报披露记录"}
    if window:
        return {"rows":[b for b in history(root,report) if b["date"]<=end],"day":report["day"],"source":"CSMAR TRD_Dalyr · 原始不复权日线"}
    # With date-only precision the release-day bar cannot consume report text.
    if end<=report["day"]:
        return {"report":report,"citation":None,"note":"披露时刻未知，披露当日不展示年报内容"}
    asset=Path(__file__).with_name("annual_chart_evidence")/(code+"_"+report["day"]+".json")
    try:
        c=json.loads(asset.read_text(encoding="utf8")) if asset.exists() else online_citation(
            code,report["name"],report["period"][:4],report["day"])
        return {"report":report,"citation":c}
    except (requests.RequestException, ValueError, RuntimeError, ImportError, OSError):
        return {"report":report,"citation":None,"note":"未取得可逐页核对的年报原文，财报引文留空"}

def review(root, body, model):
    """Model may prioritize verified observations, never supply quotes, prices or causes."""
    import math
    from .market_tools import detail
    code, start, end = (body[k] for k in ("code","start","end"))
    if not all(isinstance(v,str) for v in (code,start,end)) or not re.fullmatch(r"[0-9]{6}(?:\.(?:SH|SZ|BJ))?",code):
        raise ValueError("股票或选区无效")
    if date.fromisoformat(start)>date.fromisoformat(end):
        raise ValueError("起止日期倒置")
    packet=lookup(root,code[:6],end)
    report=packet.get("report")
    citation=packet.get("citation")
    if not report or not citation:
        raise ValueError("缺少所选时点可引用的年报原件")
    rows=history(root,report) if body.get("archive") is True else detail(code,root)["rows"]
    bars=[b for b in rows if start<=b["date"]<=end]
    if not bars or bars[0]["date"]!=start or bars[-1]["date"]!=end:
        raise ValueError("数据版本已变化，请重新框选")
    # Bind the response to the exact UI series, including the order and numeric values.
    if [[b[k] for k in ("date","open","high","low","close","volume")] for b in bars]!=body.get("displayed"):
        raise ValueError("所见行情与当前档案不一致，请刷新图表")
    options={}
    for key,label,part in (("before","披露前",[b for b in bars if b["date"]<report["day"]]),
                           ("after","披露后",[b for b in bars if b["date"]>report["day"]])):
        if part:
            change=100*(part[-1]["close"]/part[0]["open"]-1)
            volume=sum(b["volume"] for b in part)/len(part)
            if not math.isfinite(change) or not math.isfinite(volume):
                raise ValueError("选区数据无效")
            options[key]=f"{label}的 {len(part)} 根日线，首开至末收变化 {change:+.2f}%，日均成交 {volume:,.0f} 股。"
    if "after" not in options:
        raise ValueError("没有可与年报并读的披露后日线")
    options["filing"]=f"年报第 {citation['page']} 页记载：{citation['quote']}"
    prompt={"period":report["period"],"disclosed":report["day"],"selected":[start,end],"options":options}
    answer=json.loads(model.chat("按研究价值选择并排序应并读的证据。只返回 JSON 对象，键 focus，值为 options 中不重复的键列表，必须含 after 和 filing，可含 before。不得生成价格归因或引文。",json.dumps(prompt,ensure_ascii=False)))
    keys=answer.get("focus") if isinstance(answer,dict) else None
    if not isinstance(keys,list) or not all(isinstance(k,str) and k in options for k in keys) or len(set(keys))!=len(keys) or not {"after","filing"}<=set(keys):
        raise ValueError("模型未返回可核对的证据组合")
    return {"observations":[options[k] for k in keys],"cause":None}
