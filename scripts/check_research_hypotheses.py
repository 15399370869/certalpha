"""Read-only direction audit of historical V2 proposals. Does not regenerate model text."""
from collections import Counter
from pathlib import Path
import argparse
import json
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from certalpha.autoresearch_benchmark import verify
from certalpha.factor_repair import Formula
from certalpha.research_contract import change, check_words, Rejected


def audit(d):
    chain = verify(d)
    proposals = {}
    directed, original, rejected = [], [], []
    counts = Counter()
    with (d / "events.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            event = json.loads(line)
            if event["kind"] != "PROPOSAL":
                continue
            item = event["payload"]
            cid = item["candidate_id"]
            proposals[cid] = item
            if cid.split("/")[0][-1] not in "CDEF" or not item.get("edit", "").startswith("window="):
                continue
            parent = Formula(**proposals[item["parent_candidates"][0]]["formula"])
            child = Formula(**item["formula"])
            diff = change(parent, child, item["edit"])
            directed.append(cid)
            if child.window > parent.window and re.match("^缩短.{0,12}窗口", item["hypothesis"]):
                original.append(cid)
            try:
                check_words(item["hypothesis"], diff)
            except Rejected as exc:
                rejected.append(cid)
                counts[str(exc)] += 1
    return dict(run=d.name, tail=chain["tail"], window_edits=len(directed), prior_flags=len(original),
                caught=len(set(original) & set(rejected)), missed=sorted(set(original)-set(rejected)),
                additional_flags=sorted(set(rejected)-set(original)), counts=dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    result = audit(parser.parse_args().directory)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["missed"]:
        raise SystemExit(1)
