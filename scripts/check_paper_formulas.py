"""Offline reproduction. Supply the public v3 PDF as a local file, no model/API required."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from certalpha.paper_formulas import extract,paper


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pdf",type=Path)
    cli.add_argument("--signals",action="store_true",help="read the registered development panel")
    args=cli.parse_args()
    result=extract(args.pdf.read_bytes(),extended=True)
    if result!=paper(extended=True):
        raise ValueError("索引与原文提取结果不同，请核查版本")
    mapped=[r for r in result["rows"] if r.get("expression")]
    msg=dict(total=len(result["rows"]),compiled=len(mapped),sha256=result["sha256"])
    if args.signals:
        from certalpha.signal_neighbors import panel_data,paper_signal,coverage,POLICY
        from certalpha.research_inputs import supplement
        panel,eligible,msg["panel_hash"]=supplement(*panel_data())
        msg["days"]={}
        for row in mapped:
            value=paper_signal(row,panel,eligible)
            msg["days"][row["number"]]=coverage(value)["signal_days"]
        msg["insufficient"]=[k for k,n in msg["days"].items() if n<POLICY["min_common_days"]]
        msg["usable"]=len(mapped)-len(msg["insufficient"])
    print(json.dumps(msg,ensure_ascii=False))


if __name__=="__main__":
    main()
