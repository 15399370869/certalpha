"""Display-only stock names from the roster for each replay day."""
from pathlib import Path

from data import checked_json, read_json


def with_stock_names(frame, root, date_column):
    result = frame.copy()
    result["stock_name"] = "简称未收录"
    for day, group in result.groupby(date_column):
        bundle = Path(root) / str(day) / "bundle.json"
        if not bundle.is_file():
            continue
        ref = read_json(bundle).get("roster")
        if not ref:
            continue
        names = {row["code"]: row["name"].strip() for row in checked_json(ref)
                 if row.get("roster_asof") == day and row.get("name", "").strip()}
        codes = group["instrument"].astype(str).str.removeprefix("'").str.zfill(6)
        result.loc[group.index, "stock_name"] = codes.map(names).fillna("简称未收录")
    return result
