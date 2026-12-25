"""Keep the calculation history intact until signals have been evaluated."""
import numpy as np
import pandas as pd


SIGNAL_VERSION = "daily-members-single-warmup-v2"
SCORE_VERSION = "selection-score-v1"


def selection_sign(params):
    """Legacy unsigned formulas select high scores. Never infer a sign from returns."""
    sign = params.get("direction", 1)
    if type(sign) is not int or sign not in (-1, 1):
        raise ValueError("交易方向必须是整数 1 或 -1")
    return sign


def score_metadata(params, pr):
    """Prescreen metrics use selection scores; expose formula diagnostics separately."""
    sign = selection_sign(params)
    valid = getattr(pr, "icir_valid", False)
    return dict(score_basis=SCORE_VERSION, selection_sign=sign,
                direction_declared="direction" in params,
                raw_rankic=sign * pr.mean_rankic if valid else None,
                raw_icir=sign * pr.icir if valid else None)


def align_members(mask, index, columns):
    aligned = mask.reindex(index=index, columns=columns)
    if not aligned.isin([True, False, 0, 1]).all().all():
        raise ValueError("股票池成员状态缺失或不是布尔值")
    return aligned.astype(bool)


def with_membership(panel, mask):
    """Expose a separately supplied universe to every nested rank and prefix."""
    if mask is None:
        return panel
    multi = isinstance(panel.columns, pd.MultiIndex)
    close = panel["close"] if multi else panel
    active = align_members(mask, close.index, close.columns)
    if multi and "universe_member" in panel:
        current = align_members(panel["universe_member"], close.index, close.columns)
        if current.equals(active):
            return panel
        # An external screen may narrow but never extend the source universe.
        out = panel.copy()
        out.loc[:, ("universe_member", slice(None))] = (
            current & active).reindex(columns=panel["universe_member"].columns).to_numpy()
        return out
    if not multi:
        return pd.concat({"close": close, "universe_member": active}, axis=1)
    out = pd.concat([panel, pd.concat({"universe_member": active}, axis=1)], axis=1)
    out.attrs = panel.attrs.copy()
    return out


def signal_window(scores, source, mask=None):
    """Evaluate first, then slice once. Eligibility never depends on future labels."""
    close = source["close"] if isinstance(source.columns, pd.MultiIndex) else source
    if (not isinstance(scores, pd.DataFrame) or not scores.index.equals(close.index)
            or not scores.columns.equals(close.columns)):
        raise ValueError("因子日期无法对齐或股票列与行情不一致")
    if mask is None and isinstance(source.columns, pd.MultiIndex) and "universe_member" in source:
        mask = source["universe_member"]
    if mask is not None:
        active = align_members(mask, close.index, close.columns)
        scores = scores.where(active)
        counts = active.sum(axis=1)
    else:
        counts = pd.Series(len(close.columns), index=close.index)
    usable = (counts > 0) & (np.isfinite(scores).sum(axis=1) * 2 >= counts)
    first = usable[usable].index[0] if usable.any() else source.index[0]
    scores = scores.loc[first:]
    counts = counts.loc[first:]
    return scores, {
        "version": SIGNAL_VERSION,
        "input_start": str(source.index[0])[:10],
        "evaluation_start": str(first)[:10],
        "warmup_days": len(source) - len(scores),
        "valid_rows": int(usable.sum()),
        "evaluation_days": len(scores),
        "members_min": int(counts.min()),
        "members_max": int(counts.max()),
        "union_stocks": len(close.columns),
    }
