"""Daily CSMAR style exposures shared by workspace attribution and frozen studies."""
import pandas as pd

from .evidence_units import sha256_file
from .industry_pit import industry_pit_asof
from .neutralize import build_size_mv


def exposures(days, codes, root):
    # P0218 has retroactively dated rows predating the 2021-07-30 release.
    if days.min() < pd.Timestamp("2021-07-31"):
        raise ValueError("评价区间早于申万 2021 行业分类发布后的可用期，拒绝使用事后回填行业")
    cap_files = sorted(p for year in sorted(set(days.year))
                       for p in (root / "TRD_Dalyr").glob(f"{year}_*.parquet"))
    industry_files = sorted(p for p in (root / "STK_INDUSTRYCLASS").glob("*.parquet")
                            if int(p.name[:4]) <= days[-1].year)
    if not cap_files or not industry_files:
        raise ValueError("缺少评价期间的流通市值或历史行业文件")
    cap = pd.concat([pd.read_parquet(p, columns=["Stkcd", "Trddt", "Dsmvosd"],
                                     filters=[("Stkcd","in",list(codes)),("Trddt",">=",days[0].date().isoformat()),
                                              ("Trddt","<=",days[-1].date().isoformat())]) for p in cap_files])
    cap = cap[cap.Stkcd.isin(codes)].copy()
    cap["Trddt"] = pd.to_datetime(cap.Trddt)
    # Source unit is thousand CNY. Do not carry observations across dates.
    mv = cap.pivot(index="Trddt", columns="Stkcd", values="Dsmvosd").reindex(index=days, columns=codes)
    size = build_size_mv(mv.apply(pd.to_numeric, errors="coerce") * 1000)
    records = pd.concat([pd.read_parquet(p, columns=[
        "Symbol", "IndustryClassificationID", "ImplementDate", "IndustryCode"],
        filters=[("IndustryClassificationID","==","P0218"),("Symbol","in",list(codes)),
                 ("ImplementDate","<=",days[-1].date().isoformat())]) for p in industry_files])
    records = records.loc[(records.IndustryClassificationID == "P0218") & records.Symbol.isin(codes)].copy()
    records["IndustryCode"] = records.IndustryCode.astype("string").str.extract(r"^(\d{2})\d{4}$")[0]
    if records.groupby(["Symbol", "ImplementDate"]).IndustryCode.nunique(dropna=False).gt(1).any():
        raise ValueError("同日同股有冲突的行业记录")
    industry, _ = industry_pit_asof(records, days, list(codes), "P0218")
    hashes = {p.relative_to(root).as_posix(): sha256_file(str(p)) for p in cap_files + industry_files}
    return size, industry, hashes
