"""Local-only, immutable pre-screen panels. Never put observations in a chat prompt."""
from hashlib import sha256
from pathlib import Path
from zipfile import BadZipFile
import re

import numpy as np
import pandas as pd

from .prescreen import daily_rank_ic

FILE = "exploration_pair_v1.npz"


def _summary(days, names, good):
    if len(days) == 0:
        raise ValueError("配对面板缺少有效日期")
    return dict(version=1, dates_hash=sha256(days.tobytes()).hexdigest(),
                securities_hash=sha256(names.tobytes()+np.packbits(good).tobytes()).hexdigest(),
                start=str(days[0]), end=str(days[-1]), dates=len(days), cells=int(good.sum()))


def save_panel(folder, factor, returns, mask, *, calendar_ic=None):
    if mask is not None:
        factor = factor.where(mask.reindex_like(factor).fillna(False))
    if calendar_ic is None:
        calendar_ic = daily_rank_ic(factor, returns).reindex(factor.index)
    valid = calendar_ic.dropna().index
    x = factor.loc[valid].to_numpy(dtype=float)
    y = returns.loc[valid].to_numpy(dtype=float)
    good = np.isfinite(x) & np.isfinite(y)
    days = np.array([str(d)[:10] for d in valid])
    names = np.array([str(s) for s in factor.columns])
    if len(set(days)) != len(days) or len(set(names)) != len(names):
        raise ValueError("配对面板日期或证券标识重复")
    summary = _summary(days, names, good)
    path = Path(folder) / FILE
    calendar = np.array([str(d)[:10] for d in factor.index])
    with path.open("xb") as stream:
        np.savez_compressed(stream, dates=days, symbols=names, x=np.where(good,x,np.nan),
                            y=np.where(good,y,np.nan), calendar=calendar,
                            daily_ic=calendar_ic.to_numpy(dtype=float))
    return dict(summary, sha256=sha256(path.read_bytes()).hexdigest())


def _load(root, experiment):
    from io import BytesIO
    if root is None:
        raise ValueError("缺少配对面板目录")
    ident = experiment["run_id"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,120}",ident):
        raise ValueError("无效实验编号")
    path=(Path(root)/ident/FILE).resolve()
    if path.parent.parent != Path(root).resolve():
        raise ValueError("面板路径异常")
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=experiment["panel"]["sha256"]:
        raise ValueError("面板指纹不符")
    with np.load(BytesIO(raw),allow_pickle=False) as data:
        days, names = data["dates"], data["symbols"]
        x, y = (pd.DataFrame(data[k], index=days, columns=names) for k in ("x","y"))
        good = np.isfinite(x.to_numpy()) & np.isfinite(y.to_numpy())
        if any(experiment["panel"].get(k) != v for k,v in _summary(days,names,good).items()):
            raise ValueError("配对面板与登记的日期、证券或覆盖数不一致")
        if not x.index.is_unique or not x.index.is_monotonic_increasing or not x.columns.is_unique:
            raise ValueError("配对面板日期或证券集合无效")
        scope = experiment.get("scope")
        if scope and (x.index[0],x.index[-1]) != (scope["metric_start"],scope["metric_end"]):
            raise ValueError("配对面板与登记的指标区间不一致")
        calendar = pd.Index(data["calendar"]) if "calendar" in data else None
        return x, y, calendar


def compare(root,parent,child):
    try:
        x,y,first=_load(root,parent)
        z,t,second=_load(root,child)
    except (BadZipFile, EOFError, IndexError) as exc:
        raise ValueError("配对面板文件损坏") from exc
    calendar = first.union(second) if first is not None and second is not None else None
    design = parent.get("design", {}).get("trading_design") or {}
    return paired_metrics(x,y,z,t,calendar,design.get("label_horizon_days"))


def paired_metrics(x, y, z, t, calendar, horizon):
    from .statistical_validation import hac_mean, InferencePolicy
    sizes = [len(daily_rank_ic(a,b).dropna()) for a,b in ((x,y),(z,t))]
    cells = [int((np.isfinite(a) & np.isfinite(b)).to_numpy().sum()) for a,b in ((x,y),(z,t))]
    days=x.index.intersection(z.index)
    names=x.columns.intersection(z.columns)
    x,y,z,t=[frame.loc[days,names] for frame in (x,y,z,t)]
    valid=np.isfinite(x)&np.isfinite(z)&np.isfinite(y)&np.isfinite(t)
    if ((y!=t)&valid).any().any():
        raise ValueError("共同样本的收益标签不一致")
    ic=pd.concat([daily_rank_ic(v.where(valid),y) for v in (x,z)],axis=1).dropna()
    if len(ic)<20:
        raise ValueError("共同有效截面不足20日")
    std=ic.std()
    diff = ic.iloc[:,1] - ic.iloc[:,0]
    inference = {"status":"insufficient","reason":"缺少完整交易日历或标签期限"}
    if calendar is not None and horizon:
        inference = hac_mean(diff.reindex(calendar), direction=1, policy=InferencePolicy(horizon=horizon))
    common = valid.loc[ic.index]
    return dict(dates=len(ic), cells=int(common.to_numpy().sum()),
                start=str(ic.index[0])[:10], end=str(ic.index[-1])[:10],
                dates_hash=sha256(np.array(ic.index.astype(str),dtype="U10").tobytes()).hexdigest(),
                securities_hash=sha256(np.array(names.astype(str),dtype=str).tobytes()
                                       + np.packbits(common.to_numpy()).tobytes()).hexdigest(),
                original_dates=sizes, original_cells=cells,
                rankic_delta=float(diff.mean()), inference=inference,
                rankic=ic.mean().tolist(),
                icir=[float(m/s) if s>1e-12 else None for m,s in zip(ic.mean(),std)])
