"""对任意运行目录生成/刷新图文报告 (markdown + PNG).

用法:
    python scripts/live_report.py certalpha_runs/d3_agent_real            # 一次性
    python scripts/live_report.py certalpha_runs/d3_agent_real --watch 10 # 每10s刷新

数据源: 优先 live_results.jsonl(实时流, 跑一半也能出快照), 回退
ledger.jsonl + rejection_log.jsonl(历史 run)。产物落在 <workdir>/report/。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha.autoreport import build_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workdir", help="运行目录 (含 ledger.jsonl 或 live_results.jsonl)")
    ap.add_argument("--watch", type=int, default=0, metavar="SEC",
                    help="每 N 秒刷新一次(Ctrl-C 退出); 0=只生成一次")
    ap.add_argument("--out", default=None, help="报告输出目录(默认 <workdir>/report)")
    args = ap.parse_args()

    wd = Path(args.workdir)
    if not wd.exists():
        print(f"目录不存在: {wd}")
        sys.exit(2)

    while True:
        rep = build_report(str(wd), out_dir=args.out)
        ts = time.strftime("%H:%M:%S")
        print(f"[{ts}] {rep['source']}: {rep['n_rows']} 条记录, 入池 {rep['n_passed']}"
              f" → {rep['report_md']} (+{len(rep['charts'])} PNG)")
        if not args.watch:
            break
        try:
            time.sleep(args.watch)
        except KeyboardInterrupt:
            break


if __name__ == "__main__":
    main()
