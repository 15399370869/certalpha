"""Local common cross-section for parent selection. Never export daily panels."""
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import BadZipFile

import numpy as np
import pandas as pd

from .factor_window import selection_sign
from .paired_evidence import _load
from .prescreen import daily_rank_ic


def _read(root, row):
    ident = row["run_id"]
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,120}", ident):
        raise ValueError("实验编号无效")
    raw = (root / ident / "report_snapshot.json").read_bytes()
    if sha256(raw).hexdigest() != row["snapshot_sha256"]:
        raise ValueError("快照指纹变更")
    snap = json.loads(raw)
    memory = snap["research_memory"]
    if (snap["runId"] != ident or snap["factor"]["expression"] != row["expression"]
            or memory["comparison"] != row["comparison"]):
        raise ValueError("实验绑定不一致")
    panel = memory["sample"]
    if panel.get("version") != 1:
        raise ValueError("面板版本不支持")
    x,y,_ = _load(root,dict(run_id=ident,scope=row["context"],panel=panel))
    return x * selection_sign(row["design"]), y


def _common(rows, panels):
    days, names = panels[0][0].index, panels[0][0].columns
    for x,_ in panels[1:]:
        days = days.intersection(x.index)
        names = names.intersection(x.columns)
    # Only rank on securities that have valid observations for every candidate.
    aligned = [(x.loc[days,names],y.loc[days,names]) for x,y in panels]
    valid = pd.DataFrame(True, index=days, columns=names)
    for x,y in aligned:
        valid &= np.isfinite(x) & np.isfinite(y)
    returns = aligned[0][1]
    if any(((y != returns) & valid).any().any() for _,y in aligned[1:]):
        raise ValueError("收益标签不一致")
    if len(days)<20 or len(names)<10:
        raise ValueError("共同日期或股票不足")
    daily = pd.concat([daily_rank_ic(x.where(valid), returns) for x,_ in aligned], axis=1).dropna()
    if len(daily)<20:
        raise ValueError("共同有效截面不足20日")
    stats = {}
    for i,row in enumerate(rows):
        series = daily.iloc[:,i]
        mean, sd = float(series.mean()), float(series.std())
        stats[row["run_id"]] = dict(rankic=mean, icir=mean/sd if sd>1e-12 else None)
    return dict(start=str(daily.index[0])[:10], end=str(daily.index[-1])[:10],
                dates=len(daily), cells=int(valid.loc[daily.index].to_numpy().sum()), metrics=stats)


def _reference_styles(root,rows,panels):
    # Historical panels contain only labelled observations. Never simulate
    # a portfolio on this mask or expose these figures as realised returns.
    from .paired_style import signal_styles
    from .csmar_loader import CSMAR_DIR
    try:
        evidence=[]
        for row in rows:
            raw=(root/row["run_id"]/"report_snapshot.json").read_bytes()
            if sha256(raw).hexdigest()!=row["snapshot_sha256"]:
                raise ValueError("归档已变化")
            evidence.append(json.loads(raw)["style_attribution"]["exposure_files"])
        days,names = panels[0][0].index,panels[0][0].columns
        for x,_ in panels[1:]:
            days=days.intersection(x.index)
            names=names.intersection(x.columns)
        frames={r["run_id"]:x.loc[days,names] for r,(x,_) in zip(rows,panels)}
        label=panels[0][1].loc[days,names]
        valid=np.isfinite(label)
        for _,y in panels[1:]:
            valid &= np.isfinite(y.loc[days,names])
        return signal_styles(frames,label,valid,Path(CSMAR_DIR),expected=evidence)[0]
    except (ValueError,TypeError,KeyError,OSError,AttributeError,ArithmeticError):
        return dict(status="insufficient",reason="历史行业、市值版本或共同有效样本证据不足。")


def compare_candidates(history, rows):
    """Use only rows already admitted by the exploration and version policy."""
    if len(rows)<2:
        return dict(status="insufficient", note="同范围记录不足两条，无法比较。")
    try:
        versions=set()
        designs=[]
        for row in rows:
            ctx=row["context"]
            fields=[ctx[k] for k in ("data_source","universe","protocol_hash","data_version",
                                      "data_start","data_end")]
            fields.extend([ctx["cost_assumption"]["cost_hash"], row["design"]["trading_design"],
                           row["comparison"]])
            if any(not v or str(v).lower() in ("unknown","unverified") for v in fields+[ctx["code_version"]]):
                raise ValueError("缺少版本或口径")
            designs.append(fields)
            versions.add(ctx["code_version"])
        if any(d != designs[0] for d in designs[1:]):
            raise ValueError("股票池、数据版本、日期、协议、成本或交易设计不同")
        root=Path(history).parent
        panels=[_read(root,row) for row in rows]
        result=_common(rows,panels)
    except (ValueError,KeyError,IndexError,TypeError,AttributeError,OSError,ArithmeticError,EOFError,BadZipFile) as exc:
        detail=str(exc)[:90] if isinstance(exc,ValueError) else "面板或口径证据不完整"
        return dict(status="insufficient", note="共同样本不可比，"+detail+"。禁止按原区间指标排名。")
    mixed=len(versions)>1
    if not mixed and rows[0]["comparison"].get("source")=="csmar":
        result["style"]=_reference_styles(root,rows,panels)
    return dict(result, status="diagnostic" if mixed else "aligned",
                note=("代码版本不同，仅供探索诊断。请统一版本重算后再比较优劣。" if mixed
                      else "相同代码版本，按相同证券日重算。指标差异不代表统计显著。"))
