"""Freeze a local execution panel against a previous two-factor P2 study."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd

from certalpha.pit_data import get_panel, get_corporate_actions
from certalpha.portfolio_execution import REQUIRED_FIELDS
from certalpha.csmar_loader import load_index_close_b


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(source, out):
    out.mkdir(parents=True, exist_ok=False)
    meta = json.loads((source / "input.json").read_text(encoding="utf8"))
    old_path = source / "panel.parquet"
    if digest(old_path) != meta["data_sha256"]:
        raise ValueError("P2 source digest mismatch")
    old = pd.DataFrame(pd.read_parquet(old_path), copy=False)
    cfg = meta["payload"]
    ref = pd.read_csv(source / "final/by_date.csv", parse_dates=["date"])
    start = cfg["start"]
    stop = str(old.index[old.index.get_loc(ref.date.iloc[-1]) + cfg["horizon"]].date())
    days = old.loc[start:stop].index
    for code in ("H00300", "000300"):
        b = load_index_close_b(code).reindex(days)
        print(code, len(b), "missing", b.isna().sum(), flush=True)
        if code == "000300" and b.last_valid_index() is not None:
            b = b.loc[:b.last_valid_index()]
        if len(b) >= 3 and b.gt(0).all():
            b.to_csv(out / "benchmark.csv", index_label="date")
            break
    else:
        raise ValueError("no contiguous benchmark")
    actions = get_corporate_actions(codes=old["close"].columns, start=start, end=stop)
    (out / "actions.json").write_text(json.dumps(actions, default=str), encoding="utf8")
    print("events", len(actions["rows"]), "loading PIT")
    fields = REQUIRED_FIELDS | {"limit_status_known", "industry", "total_mv"} | set(old.columns.levels[0])
    pit = get_panel(fields=sorted(fields), universe=cfg["universe"],
                    start=str((pd.Timestamp(start)-pd.Timedelta(days=240)).date()),
                    end=cfg["end"], asof_rule="after_close", adjustment="csmar_total_return")
    data = pd.DataFrame(pit.data, copy=False)
    data.to_parquet(out / "panel.parquet")
    (out / "pit.json").write_text(json.dumps(pit.metadata, default=str), encoding="utf8")
    print(data.shape)
    pd.testing.assert_frame_equal(data.loc[:, old.columns], old, check_exact=True)
    from certalpha.style_exposures import exposures
    _, groups, hashes = exposures(data.index, data["close"].columns, Path("data_csmar"))
    groups.to_parquet(out / "industry.parquet")
    meta["style_sources"] = hashes
    meta["industry"] = "P0218"
    (out / "reference.csv").write_bytes((source / "final/by_date.csv").read_bytes())
    meta["files"] = {p.name: digest(p) for p in out.iterdir() if p.is_file()}
    (out / "manifest.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.out)
