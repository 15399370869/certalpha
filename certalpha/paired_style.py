"""Same-day style comparisons. Forward labels are never used for portfolio eligibility."""
from pathlib import Path
from hashlib import sha256

import numpy as np
import pandas as pd

from .prescreen import daily_rank_ic
from .style_attribution import matched_scores, contributions
from .style_exposures import exposures
from .evaluation_protocol import content_hash

LEGS = ("raw", "industry", "size", "joint")


def _stable_scores(frame, scale):
    # A tiny least-squares rounding error must not break a mathematical tie.
    # Quantize only the diagnostic residuals, relative to that day's raw scale.
    denom=scale.where(scale.gt(0),1.0)
    return frame.div(denom,axis=0).round(11).mul(denom,axis=0)


def _transform(frames, member, root):
    sample = member.fillna(False).astype(bool).copy()
    for frame in frames.values():
        if not frame.index.equals(sample.index) or not frame.columns.equals(sample.columns):
            raise ValueError("证券日未对齐")
        sample &= np.isfinite(frame)
    dates = pd.DatetimeIndex(sample.index)
    size, sector, files = exposures(dates, list(sample.columns), root)
    if not size.index.equals(dates) or not sector.index.equals(dates):
        raise ValueError("暴露日期不一致")
    size.index = sector.index = sample.index
    matched = sample & np.isfinite(size) & sector.notna()
    if not matched.any().any():
        raise ValueError("缺少同期行业或流通市值")
    legs = {k:matched_scores(frame, sample, size, sector)[0] for k,frame in frames.items()}
    for variants in legs.values():
        scale=variants["raw"].abs().max(axis=1)
        for leg in LEGS[1:]:
            variants[leg]=_stable_scores(variants[leg],scale)
    return legs, matched, files


def signal_styles(frames, y, member, root, *, expected=None, folder=None):
    legs, matched, files = _transform(frames, member, root)
    if expected is not None and any(not files or any(m.get(k)!=v for k,v in files.items()) for m in expected):
        raise ValueError("归档行业或市值文件版本不一致")
    mask = matched & np.isfinite(y)
    # Every leg uses identical dates, including after a degenerate cross-section drops out.
    ic = pd.DataFrame({(k,leg):daily_rank_ic(v[leg].where(mask), y)
                       for k,v in legs.items() for leg in LEGS}).dropna()
    if len(ic)<20:
        raise ValueError("四组共同有效截面不足20日")
    counts = mask.loc[ic.index].sum(axis=1)
    result = dict(status="computed", dates=len(ic), cells=int(counts.sum()),
                  start=str(ic.index[0])[:10], end=str(ic.index[-1])[:10],
                  exposures_hash=content_hash(files), residual_scale_decimals=11,
                  rankic={k:{leg:float(ic[k,leg].mean()) for leg in LEGS} for k in frames})
    if folder is not None:
        path=Path(folder)/"paired_styles.csv"
        ic.columns = [f"{k}_{leg}" for k,leg in ic.columns]
        ic.insert(0,"stocks",counts)
        ic.to_csv(path,index_label="date",date_format="%Y-%m-%d",mode="x")
        result["daily_sha256"]=sha256(path.read_bytes()).hexdigest()
    return result, legs


def attach_delta(result, metric):
    vals = result[metric]
    diff = {k:vals["child"][k]-vals["parent"][k] for k in LEGS}
    result[metric+"_delta"] = diff
    result[metric+"_effects"] = contributions(diff)


def branch_styles(parent, child, y, member, root, *, folder=None, execute=None):
    try:
        result, legs = signal_styles(dict(parent=parent,child=child), y, member, root,folder=folder)
        attach_delta(result, "rankic")
    except (ValueError,KeyError,IndexError,ArithmeticError,TypeError,OSError) as exc:
        return dict(status="insufficient",reason="共同样本风格归因证据不足。"+str(exc)[:110])
    if execute is not None:
        try:
            net, proofs, key = {}, {}, None
            for name, variants in legs.items():
                net[name],proofs[name]={},{}
                for leg,scores in variants.items():
                    journal, value, protocol = execute(scores)
                    ident=journal["identity"]
                    identity=(journal["dates"],ident["cost_hash"],ident.get("liquidity_history_hash"),
                              journal["initial_cash_cents"],protocol)
                    if key is not None and identity!=key:
                        raise ValueError("交易日历、成本、流动性历史、资金或执行协议不一致")
                    key=identity
                    if not np.isfinite(value) or not journal.get("complete"):
                        raise ValueError("不完整的交易证据")
                    net[name][leg]=float(value)
                    proofs[name][leg]=journal["sha256"]
            result.update(net=net,journals=proofs,cost_hash=key[1],
                          net_start=str(parent.index[0])[:10],net_end=str(parent.index[-1])[:10])
            attach_delta(result,"net")
        except (ValueError,KeyError,IndexError,ArithmeticError,TypeError,OSError) as exc:
            result["net_reason"]="四组净收益证据不足。"+str(exc)[:160]
    return result


def verify_style(folder, result):
    if not result or result.get("status")=="insufficient":
        return True
    if result.get("status")!="computed":
        return False
    path=Path(folder)/"paired_styles.csv"
    if path.is_symlink() or sha256(path.read_bytes()).hexdigest()!=result["daily_sha256"]:
        return False
    df=pd.read_csv(path,index_col="date",float_precision="round_trip")
    if (not df.index.is_unique or not df.index.is_monotonic_increasing or len(df)<20
            or len(df)!=result["dates"] or df.stocks.sum()!=result["cells"]
            or df.index[0]!=result["start"] or df.index[-1]!=result["end"]
            or not np.isfinite(df.to_numpy()).all()):
        return False
    for k in ("parent","child"):
        if any(abs(df[k+"_"+leg].mean()-result["rankic"][k][leg])>1e-12 for leg in LEGS):
            return False
    for metric in ("rankic","net"):
        if metric in result:
            check={metric:result[metric]}
            attach_delta(check,metric)
            if any(check[k]!=result.get(k) for k in check):
                return False
    return True
