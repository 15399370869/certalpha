"""Fixed development experiment. Research only; never reads a final holdout."""
import hashlib
import json
import re
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

from ._paths import NOTES_DIR
from .expression_close_ledger import ENGINE_VERSION, simulate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"certalpha_runs"/"research_comparison_v1"
ARMS = {"base":(False,False), "rag":(True,False), "feedback":(False,True), "both":(True,True)}
ATOMS = ("momentum","reversal","low_vol","volume_contraction","range_contraction")
WINDOWS = (5,10,20,40)
FIELDS = sorted("close high low open volume amount universe_member has_market_row is_listed is_suspended limit_status_known is_limit_up is_limit_down".split())
MODEL = "deepseek-v4.1-flash"
BUDGET = 4
PROTOCOL = dict(id="research_comparison_v1", type="single_block_development_pilot", final_holdout_used=False,
    universe="hs300", data_start="2020-08-01", data_end="2023-12-31", model_fit="2021",
    feedback_and_selection="2022", delayed_comparison="2023", rag_cutoff="2021-12-31", arms=ARMS,
    attempts_per_arm=BUDGET, full_backtest_slots_per_arm=BUDGET, retries=0, proposal_model=MODEL,
    temperature=0.3, max_tokens=1100, feedback_gate="2022 accrued net return strictly above zero",
    primary_metric="mean 2023 net return of all four attempts; withheld if any slot missing",
    rank_model="mean of one or two signed within-universe percentile ranks",
    top_n=30, rebalance_days=5, capital_cny=1000000, entry="next close", engine=ENGINE_VERSION,
    costs="commission 3bp each side, sell tax 5bp, no slippage/impact",
    phase4="4 configurations per arm in 2022, 1 selected per arm in 2023; no retraining after selection",
    feature_menu=ATOMS, windows=WINDOWS)

def digest(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def write(p,obj):
    b=json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=str)
    tmp=p.with_suffix(p.suffix+".tmp");tmp.write_text(b,encoding="utf8");tmp.replace(p)

def read(p):
    return json.loads(p.read_bytes())

def prepare(out):
    from .pit_data import get_panel
    if (out/"panel.parquet").exists(): raise FileExistsError("panel already exists")
    d=get_panel(fields=FIELDS,universe="hs300",start=PROTOCOL["data_start"],end=PROTOCOL["data_end"],
                asof_rule="after_close",adjustment="csmar_total_return",availability_lag=0)
    path=out/"panel.parquet";d.data.to_parquet(path)
    write(out/"panel_meta.json",{k:d.metadata[k] for k in ("source","query_hash","contract_hash","query","pit_data_version")}|{"sha256":digest(path)})

def sources():
    # Frozen retrieval over three analyst-written abstracts. Date and supporting
    # passage are checked against the original report, never a later research note.
    cards=[(12,"特征个数并非越多越好","该报告在自身选股实验中观察到，增加特征数未持续改善效果。","价量 特征 冗余"),
           (14,"时序交叉验证","该报告讨论时序交叉验证和过拟合；划分应尊重时间顺序。","验证 过拟合"),
           (18,"周频调仓","该报告比较多种调仓频率；周频在其特定实验中表现较好。","价量 调仓 周频")]
    manifest={r["no"]:r for r in read(Path(NOTES_DIR)/"ht_manifest.json")}
    out=[]
    for n,anchor,abstract,tags in cards:
        r=manifest[n];p=Path(NOTES_DIR)/r["text_file"];t=p.read_text(encoding="utf8")
        m=re.search(r"(20\d\d)年\s*(\d{1,2})月\s*(\d{1,2})日",t[:600])
        if not m: raise ValueError("missing source date")
        y,mo,d=map(int,m.groups());date=f"{y}-{mo:02d}-{d:02d}"
        if date>=PROTOCOL["rag_cutoff"] or anchor not in "".join(t.split()) or date.replace("-","") not in r["file"]:
            raise ValueError(f"原文证据或日期不符 ht{n}")
        out.append(dict(id=f"ht{n}",title=r["title"],date=date,summary=abstract,url=r["url"],
                        text_file=r["text_file"],source_sha256=digest(p),tags=tags))
    # Deterministic top-2 for the fixed task, independent of all market outcomes.
    return sorted(out,key=lambda r:(-sum(k in r["tags"] for k in ["价量","特征","调仓","周频"]),r["id"]))[:2]

class Market:
    def __init__(self,out):
        meta=read(out/"panel_meta.json")
        if digest(out/"panel.parquet")!=meta["sha256"]: raise ValueError("行情指纹不符")
        self.p=pd.read_parquet(out/"panel.parquet")
        self.close=self.p["close"]
        if self.close.index.max()>pd.Timestamp(PROTOCOL["data_end"]):raise ValueError("数据超出开发期")
        self.member=self.p["universe_member"].eq(True)
        ok=self.p["has_market_row"].eq(True)&self.p["is_listed"].eq(True)&self.p["is_suspended"].eq(False)&self.p["limit_status_known"].eq(True)&self.p["volume"].gt(0)
        self.buy=ok & self.p["is_limit_up"].eq(False);self.sell=ok & self.p["is_limit_down"].eq(False)
        self.cache={}
    def feature(self,a,w):
        if (a,w) in self.cache:return self.cache[a,w]
        if a not in ATOMS or type(w) is not int or w not in WINDOWS:raise ValueError("候选不在冻结的因子空间")
        c=self.close
        if a=="momentum":x=c/c.shift(w)-1
        elif a=="reversal":x=1-c/c.shift(w)
        elif a=="low_vol":x=-c.pct_change(fill_method=None).rolling(w).std()
        elif a=="volume_contraction":x=-self.p["volume"]/self.p["volume"].rolling(w).mean()
        else:x=-((self.p["high"]-self.p["low"])/c).rolling(w).mean()
        x=x.replace([np.inf,-np.inf],np.nan).where(self.member).rank(axis=1,pct=True)-.5
        self.cache[a,w]=x
        return x
    def run(self,score,year):
        idx=self.close.loc[str(year)].index
        if len(idx)<200 or not score.loc[idx].notna().any(axis=1).any():raise ValueError("年度数据或有效得分不足")
        daily,s,_=simulate(self.close.loc[idx],score.loc[idx],PROTOCOL,buy_ok=self.buy.loc[idx],sell_ok=self.sell.loc[idx])
        eq=np.array([r["equity"] for r in daily])
        return dict(net_return=daily[-1]["net_return"],max_drawdown=float((eq/np.maximum.accumulate(eq)-1).min()),
                    commission=s["commission"],stamp_tax=s["stamp_tax"],days=len(idx),start=str(idx[0].date()),end=str(idx[-1].date()))

SYSTEM = ("你在做固定搜索空间的A股开发实验。只返回JSON对象，键 hypothesis, terms, change。"
          "terms 为含一或两项的列表，每项为 [因子名, 窗口, 方向]；可用因子名 "
          +", ".join(ATOMS)+"；窗口只能为5/10/20/40，方向只能为整数1或-1。"
          "以方向乘以截面排名，再等权合成。hypothesis 给出可证伪的中文假设；change 说明如何使用收到的失败记录，无记录则写无。")
def context(arm,round_no,docs,history):
    rag,fb=ARMS[arm]
    return dict(task="提出一个价量因子，持有5日，控制不必要的换手。",round=round_no,
                reports=[{k:r[k] for k in ("id","title","date","summary")} for r in docs] if rag else [],
                failures=[{k:r.get(k) for k in ("id","terms","failure_stage","failure_reason")} for r in history
                          if r["status"]=="failed"] if fb else [])

def valid(obj):
    terms=obj["terms"]
    if not isinstance(terms,list) or not 1<=len(terms)<=2 or not isinstance(obj["hypothesis"],str) or not obj["hypothesis"].strip():raise ValueError("生成结构不符合冻结协议")
    for a,w,d in terms:
        if a not in ATOMS or type(w) is not int or w not in WINDOWS or type(d) is not int or d not in (-1,1):raise ValueError("非法因子、窗口或方向")
    return terms

def score_for(m,terms):
    return sum(m.feature(a,w)*d for a,w,d in terms)/len(terms)

def effects(means):
    if any(m is None for m in means.values()):return None
    b,r,f,x=[means[k] for k in ARMS]
    return dict(rag=((r-b)+(x-f))/2,feedback=((f-b)+(x-r))/2,interaction=x-r-f+b)

def fixed_client():
    from scripts import workspace_server as w
    from urllib.parse import urlsplit
    from .llm_adapter import OpenAICompatClient
    name,p=next((n,p) for n,p in w._load_providers().items() if p.get("active"))
    if urlsplit(p["base_url"]).hostname!="newapi.sufe.edu.cn" or p.get("credential_storage")!=w.CREDENTIAL_STORAGE:raise ValueError("固定的模型供应商不可用")
    key=w.load_provider_key(name,w.normalize_base_url(p["base_url"]))
    if not key:raise ValueError("模型凭据不可用")
    return OpenAICompatClient(api_key=key,base_url=p["base_url"],model=MODEL,temperature=.3,max_retries=1,timeout_s=90,max_tokens=1100,stream=False,response_format={"type":"json_object"})

def experiment(out):
    docs=sources();client=fixed_client();m=Market(out)
    log={k:[] for k in ARMS}; manifest=protocol_manifest(out, docs)
    # Never reuse a trial directory, including interrupted trials.
    trial=out/"factorial";trial.mkdir();write(trial/"protocol.json",manifest)
    for i in range(BUDGET):
        for ai in range(4):
            arm=list(ARMS)[(i+ai)%4]; inp=context(arm,i+1,docs,log[arm])
            row=dict(id=f"{arm}-{i+1}",request=inp,status="failed",failure_stage="generation",terms=None)
            try:
                msg=client.chat(SYSTEM,json.dumps(inp,ensure_ascii=False))
                if client.last_model!=MODEL:raise RuntimeError("供应商返回的模型标识与冻结协议不符")
                row["response"]=msg
                obj=json.loads(msg);terms=valid(obj);row.update(hypothesis=obj["hypothesis"],terms=terms,change=obj.get("change"),model=client.last_model)
            except Exception as exc:
                row["failure_reason"]="无有效生成结果（"+type(exc).__name__+"）"
                if "模型标识" in str(exc): raise
            else:
                v=m.run(score_for(m,terms),2022);row["development"]=v
                if v["net_return"]<=0:row.update(failure_stage="2022成本后收益门槛",failure_reason="开发期成本后累计净收益没有超过零。")
                else:row.update(status="dev_pass",failure_stage=None,failure_reason=None)
            log[arm].append(row);write(trial/"attempts.json",log)
            print(row["id"],row["status"],flush=True)
    # Persist all hypotheses before opening the common comparison window.
    frozen=digest(trial/"attempts.json");evaluated={}
    for arm,rs in log.items():
        evaluated[arm]=[m.run(score_for(m,r["terms"]),2023) if r["terms"] else None for r in rs]
    means={k:sum(v["net_return"] for v in vals)/BUDGET if all(vals) else None for k,vals in evaluated.items()}
    write(trial/"results.json",dict(protocol_sha256=digest(trial/"protocol.json"),attempts_sha256=frozen,
        evaluations=evaluated,means=means,effects=effects(means),final_holdout_used=False,
        actual_full={k:sum(v is not None for v in vs) for k,vs in evaluated.items()}))

def protocol_manifest(out,docs):
    return dict(protocol=PROTOCOL,panel=read(out/"panel_meta.json"),reports=docs,system=SYSTEM,
                code_sha256=digest(Path(__file__)),engine_sha256=digest(Path(__file__).with_name("expression_close_ledger.py")))
