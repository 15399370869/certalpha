"""Collect CSMAR forward corporate-action tables with request and count receipts."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from urllib.request import HTTPRedirectHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from certalpha.forward_csmar_actions import CsmarActionEvidence, SPECS, query_spec
from certalpha.forward_daily_service import checked_active, exclusive, now
from certalpha.forward_mixed_inputs import calendar
from certalpha.forward_signal_timing import market_day, seal_allowed

API = "https://data.csmar.com/api/csmar-single/pythonQuery/"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def fetch(path, payload, headers):
    request = Request(API + path, data=json.dumps(payload).encode("utf-8"), headers=headers)
    with build_opener(NoRedirect()).open(request, timeout=30) as response:
        return json.load(response)


def collect(active):
    _, _, campaign, contract = checked_active(active)
    day = market_day(contract, now())
    if not seal_allowed(contract, day, now()):
        raise ValueError("CSMAR collection outside seal window")
    start = calendar(campaign, day, warmup=contract["warmup_sessions"])[0][0]
    roster = json.loads((campaign/"daily_sources"/day/"current_roster.json").read_text("utf-8"))["roster"]
    root = campaign/"csmar_action_sources"/day
    with exclusive(root/"collector.lock") as acquired:
        if not acquired:
            return 2
        latest = root/"latest.json"
        if latest.exists():
            previous = json.loads(latest.read_text("utf-8"))
            CsmarActionEvidence(previous["sources"], start, day, roster, contract)
            return 0
        folder = root/f"attempt_{time.time_ns()}"
        folder.mkdir()
        token_path = Path(os.environ["LOCALAPPDATA"])/"CSMAR"/"PythonAPI"/"token.txt"
        token, language, belong = token_path.read_text(encoding="utf-8").splitlines()
        headers = {"Token":token,"Lang":language,"belong":belong,"Content-Type":"application/json"}
        results = {}
        source = folder/"response.json"
        try:
            for name in SPECS:
                query = query_spec(name, start, day)
                result = results[name] = {"request": query}
                result["count"] = fetch("getDataCount", query, headers)
                if result["count"].get("code") != 0:
                    raise ValueError(f"CSMAR count rejected for {name}, code {result['count'].get('code')}")
                result["rows"] = fetch("query", query, headers)
                if result["rows"].get("code") not in (0,-5501):
                    raise ValueError(f"CSMAR query rejected for {name}, code {result['rows'].get('code')}")
        finally:
            source.write_text(json.dumps({"source":"CSMAR_PYTHON_API","observed_at":datetime.now(timezone.utc).isoformat(),
                                          "results":results},ensure_ascii=False),encoding="utf-8")
        evidence = CsmarActionEvidence([source], start, day, roster, contract)
        temporary = latest.with_suffix(".tmp")
        temporary.write_text(json.dumps({"day":day,"sources":[str(source)],"sha256":evidence.refs}),encoding="utf-8")
        os.replace(temporary,latest)
        return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--active", required=True, type=Path)
    args = parser.parse_args()
    try:
        raise SystemExit(collect(args.active))
    except (OSError, ValueError, KeyError) as exc:
        print(f"CSMAR_ACTION_CAPTURE_FAILED {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(2)
