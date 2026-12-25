"""Evidence for one issuer notice split into two CSMAR records.

Only the independent historical simulator consumes this reconciliation. It is
not a general rule for same-day actions and confers no settlement certification.
"""
from pathlib import Path

from .chat_workflow import digest, file_hash

_NOTICE = Path(__file__).resolve().parents[1] / "docs/evidence/paper_trial/600016_2018_038.pdf"
_SHA256 = "8bdcc99447ea5777f4fc0771e5a1dfde36e4ca1c47505650cef703c4b884c836"
_URL = ("https://file.finance.sina.com.cn/211.154.219.97%3A9494/MRGG/CNSESH_STOCK/"
        "2018/2018-6/2018-06-29/4548223.PDF")
_CODE, _EX = "600016", "2018-07-05"
_COMMON = dict(Stkcd=_CODE, Finyear=2017, Schedu=3, DistributionBaseShares=36485348752,
               Ddadt="2018-06-29", Regdt="2018-07-04", Exdistdt=_EX, Perspt=None)
_TRANSFER = dict(_COMMON, Disye=2, Rank=1, Annocont="10转增2股", Pertran=0.2, Btperdiv=None,
                 Atperdiv=None, Paydt="2018-07-06", Divdt=None)
_CASH = dict(_COMMON, Disye=3, Rank=2, Annocont="10股派0.9元(含税)", Pertran=None, Btperdiv=0.09,
             Atperdiv=0.09, Paydt=None, Divdt=_EX)


def reconcile(frame):
    import pandas as pd
    from .csmar_settlement import _identity
    from .special_action_guard import special_action_reason

    if file_hash(_NOTICE) != _SHA256:
        raise ValueError("600016 权益分配实施公告指纹不符。")
    match = frame["code"].eq(_CODE) & frame["ex_date"].eq(pd.Timestamp(_EX))
    legs = frame.loc[match].sort_values("Rank")
    fail = "600016 2018-07-05 两条权益记录未同时匹配实施公告，未使用部分方案。"
    if len(legs) != 2 or not frame.index.is_unique:
        raise ValueError(fail)
    observed = []
    for (_, row), expected in zip(legs.iterrows(), (_TRANSFER, _CASH)):
        if not expected.keys() <= set(row.index) or special_action_reason(_identity(row), row):
            raise ValueError(fail)
        actual = {k: None if pd.isna(row[k]) else row[k] for k in expected}
        if actual != expected:
            raise ValueError(fail)
        observed.append(actual)
    beneficiary = legs.get("Trfojb")
    if (beneficiary is None or beneficiary.isna().any() or beneficiary.nunique() != 1
            or "全体A股股东" not in str(beneficiary.iloc[0])):
        raise ValueError(fail)
    # Pages 1–2 specify one entitlement per pre-distribution share. Keep
    # both event keys and the two dates. Never compound the two share bases.
    proof = dict(announcement="民生银行 2018-038", pages=[1, 2], source_url=_URL,
                 source_sha256=_SHA256, source_rows=observed, holder=beneficiary.iloc[0],
                 source_rows_sha256=digest(observed), strict_settlement_ready=False)
    merged = legs.iloc[[0]].copy()
    for key in ("Btperdiv", "Atperdiv", "Divdt", "Numdiv"):
        if key in legs:
            merged.loc[:, key] = legs[key].iloc[1]
    merged.loc[:, "Annocont"] = "、".join(legs["Annocont"])
    return pd.concat([frame.loc[~match], merged], ignore_index=True), proof


def load_actions(codes, start, end):
    from .pit_data import _read_dividend_rows, _diagnostic_actions

    frame, audit = _read_dividend_rows(codes=codes, start=start, end=end)
    proof = None
    if _CODE in codes and start <= _EX <= end:
        frame, proof = reconcile(frame)
    result = _diagnostic_actions(frame, audit, start=start, end=end)
    if proof:
        events = [x for x in result["rows"] if x["instrument"] == _CODE and x["ex_date"] == _EX]
        if (len(events) != 1 or events[0]["cash_dividend_per_share"] != 0.09
                or (events[0]["split_numerator"], events[0]["split_denominator"]) != (6, 5)):
            raise ValueError("600016 同基数派现与转增换算不一致。")
        events[0].update(source_rows=2, notice_sha256=_SHA256)
        result["metadata"]["reconciliation"] = proof
    return result
