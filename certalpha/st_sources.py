"""ST status by observation date. Current catalog snapshots never fill historical dates."""
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import json
import os
import tempfile

TZ = ZoneInfo("Asia/Shanghai")


def current_members(document, roster, day):
    if (not roster or document.get("source") != "HITHINK_MCP/get_meta_tickers_list"
            or document.get("day") != day):
        raise ValueError("ST catalog source, roster or date missing")
    observed = datetime.fromisoformat(document["observed_at"])
    if observed.tzinfo is None or observed.astimezone(TZ).date().isoformat() != day:
        raise ValueError("ST catalog was not observed on requested date")
    members = {}
    pages = document["pages"]
    if not pages:
        raise ValueError("empty ST catalog")
    from .hithink_increment import envelope
    for i, page in enumerate(pages):
        data = envelope(page)["data"]
        if datetime.fromtimestamp(data["timestamp"]/1000, TZ).date().isoformat() != day:
            raise ValueError("ST provider timestamp does not match session")
        items = data["item"]
        if (len(items) > 10000 or (len(items) == 10000) != (i < len(pages)-1)):
            raise ValueError("incomplete ST catalog pagination")
        for x in items:
            if x["exchange"] not in ("SH", "SZ"):
                continue
            key = (x["ticker"], x["exchange"])
            name = x.get("name")
            if (key in members or x["thscode"] != ".".join(key)
                    or not isinstance(name,str) or not name.strip()):
                raise ValueError(f"invalid ST catalog identity/name: {key}")
            members[key] = "ST" in name.upper()
    st = set()
    seen = set()
    for r in roster:
        key = (r["code"], r["exchange"])
        if (r["roster_asof"] != day or key not in members or key in seen
                or not isinstance(r["name"],str) or not r["name"].strip()):
            raise ValueError(f"ST roster date or coverage mismatch: {key}")
        seen.add(key)
        if members[key] != ("ST" in r["name"].upper()):
            raise ValueError(f"ST_SOURCE_CONFLICT: {key}")
        if members[key]:
            st.add(key[0])
    return st


def capture_catalog(path, roster, day):
    path = Path(path)
    if path.exists():
        return current_members(json.loads(path.read_text(encoding="utf8")), roster, day)
    if datetime.now(TZ).date().isoformat() != day:
        raise ValueError("cannot backdate a current ST catalog")
    from scripts.collect_hithink_d2_increment import MCP
    from .hithink_increment import envelope
    client = MCP("meta")
    pages = []
    for offset in range(0, 40000, 10000):
        result = client.call("get_meta_tickers_list", dict(asset_type="a-share", limit=10000, offset=offset))
        pages.append(result)
        if len(envelope(result)["data"]["item"]) < 10000:
            break
    doc = dict(source="HITHINK_MCP/get_meta_tickers_list", day=day, pages=pages,
               observed_at=datetime.now(timezone.utc).isoformat())
    st = current_members(doc, roster, day)
    # Caller owns the daily collection lock.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf8") as f:
        tmp = Path(f.name)
        try:
            json.dump(doc, f, ensure_ascii=False)
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return st


def historical_entries(rows, vendor_code, days):
    """Bind daily BaoStock flags to the requested exchange, code and session."""
    found = {}
    for row in rows:
        if row["code"] != vendor_code or row["date"] in found:
            raise ValueError("BaoStock daily identity mismatch or duplicate session")
        found[row["date"]] = row
    for day in days:
        row = found.get(day, {})
        yield day, {"0": False, "1": True}.get(row.get("isST")), {"0": True, "1": False}.get(row.get("tradestatus"))


def auxiliary_board(folder, roster, day, members):
    """Compare an optional AKShare risk board. Never promote it to ST evidence."""
    from .forward_financial_snapshots import sha
    try:
        receipt = json.loads((folder/"success.json").read_text(encoding="utf8"))
        path = folder/"data.json"
        if sha(path) != receipt["data_sha256"]:
            raise ValueError("receipt mismatch")
        doc = json.loads(path.read_text(encoding="utf8"))
        stamp = datetime.fromisoformat(doc["retrieved_at"])
        if (doc["source"] != "AKShare/stock_zh_a_st_em" or stamp.tzinfo is None
                or stamp.astimezone(TZ).date().isoformat() != day):
            raise ValueError("not a same-day AKShare risk board")
        idx = doc["table"]["columns"].index("代码")
        codes = [row[idx] for row in doc["table"]["data"]]
        scoped = set(codes) & {r["code"] for r in roster}
        return dict(status="OBSERVED",duplicates=len(codes)-len(set(codes)),
                    only_board=sorted(scoped-members),only_primary=sorted(members-scoped))
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        return dict(status="UNAVAILABLE",reason=str(exc))
