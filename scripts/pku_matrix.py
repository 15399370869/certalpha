# -*- coding: utf-8 -*-
"""pku_matrix — d2_robust_v1 阶段1/2 矩阵驱动 (预注册 docs/预注册_D2教师鲁棒性验证_v1.md)。

阶段1 任务清单在本文件 stage1_preset() 冻结 = 机器可读预注册：
  3 种子 (43/44/45) + 8 参数单因素 (depth/trees/lr/l2 各绕冻结点一次) + 10 特征
  (R-only + 7族 LOFO + 随机删10%/20%, drop_seed=0) + 2 Alpha topK (10/15)
  共 23 配置 × fold{1,4} = 46 臂。已有 ledger 条目的臂自动跳过 (resume)。

用法:
  python3 scripts/pku_matrix.py --list
  python3 scripts/pku_matrix.py --preset stage1 --max-parallel 12
  python3 scripts/pku_matrix.py --preset stage1 --only seed44 --max-parallel 1
每臂独立 exp 目录 + 独立账本; 驱动只编排不改数值, 全部数值逻辑在 pku_robust.py。
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

FAMILIES = ["state", "mom", "risk", "kbar", "liq", "mkt", "pv"]  # feature_manifest 7 族
DEFAULT_FOLDS = [1, 4]


def stage1_preset() -> list:
    """阶段1 最小验证矩阵 (预注册 §3)。返回 [{name, arm, args}]。"""
    jobs = []

    def add(tag: str, model: str = "catr_RA", extra: tuple = ()) -> None:
        for k in DEFAULT_FOLDS:
            jobs.append({
                "name": f"robust_s1_{tag}_f{k}",
                "arm": f"s1_{tag}",
                "args": ["--models", model, "--folds", str(k), *extra],
            })

    for s in (43, 44, 45):                      # 种子维度 (42=frozen 基线)
        add(f"seed{s}", extra=("--seed", str(s)))
    for d in (4, 8):                            # 深度 4/6/8
        add(f"depth{d}", extra=("--depth", str(d)))
    for t in (200, 800):                        # 树数 200/400/800
        add(f"trees{t}", extra=("--iters", str(t)))
    for lr in ("0.03", "0.08"):                 # 学习率 0.03/0.05/0.08
        add(f"lr{lr.replace('.', '_')}", extra=("--lr", lr))
    for l in (2, 10):                           # L2 2/5/10
        add(f"l2_{l}", extra=("--l2", str(l)))
    add("Ronly", model="catr_R")                # R-only (无 alpha)
    for f in FAMILIES:                          # leave-one-family-out
        add(f"lofo_{f}", extra=("--exclude-families", f))
    add("drop10", extra=("--drop-frac", "0.10", "--drop-seed", "0"))
    add("drop20", extra=("--drop-frac", "0.20", "--drop-seed", "0"))
    for k in (10, 15):                          # Alpha top-K
        add(f"a{k}", extra=("--alpha-topk", str(k)))
    return jobs


PRESETS = {"stage1": stage1_preset}


def fold_of(args: list) -> str:
    return args[args.index("--folds") + 1] if "--folds" in args else "1"


def done_names(runs_root: Path, jobs: list) -> set:
    out = set()
    for j in jobs:
        lp = runs_root / j["name"] / "trial_ledger.json"
        if not lp.is_file():
            continue
        try:
            ents = json.loads(lp.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        want_fold = int(fold_of(j["args"]))
        model, fs = (j["args"][j["args"].index("--models") + 1]
                     if "--models" in j["args"] else "catr_RA").split("_")
        if any(e["fold"] == want_fold and e["model"] == model
               and e["featset"] == fs for e in ents):
            out.add(j["name"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="stage1", choices=sorted(PRESETS))
    ap.add_argument("--jobs", default="", help="外部 JSON 任务文件 (阶段2/自定义)")
    ap.add_argument("--list", action="store_true", help="只列任务不执行")
    ap.add_argument("--only", default="", help="仅名字含此子串的任务")
    ap.add_argument("--max-parallel", type=int, default=12)
    ap.add_argument("--runs-root", default="/gemini/data-1/robust_runs")
    ap.add_argument("--src", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--data", default="/gemini/data-1/d2_robust_001/data")
    args = ap.parse_args()

    if args.jobs:
        jobs = json.loads(Path(args.jobs).read_text(encoding="utf-8"))
    else:
        jobs = PRESETS[args.preset]()
    if args.only:
        jobs = [j for j in jobs if args.only in j["name"]]

    runs_root = Path(args.runs_root)
    src = Path(args.src)
    logs_dir = runs_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    if args.list:
        done = done_names(runs_root, jobs)
        for j in jobs:
            mark = "SKIP(done)" if j["name"] in done else "TODO"
            print(mark, j["name"], " ".join(j["args"]))
        print(f"TOTAL={len(jobs)} DONE={len(done)} TODO={len(jobs) - len(done)}")
        return

    env = os.environ.copy()
    env["CERTALPHA_PKU_CSMAR_DATA"] = args.data
    todo = [j for j in jobs if j["name"] not in done_names(runs_root, jobs)]
    import platform
    print(f"[matrix] {args.preset}: total={len(jobs)} todo={len(todo)} "
          f"parallel={args.max_parallel} start={time.strftime('%F %T')}", flush=True)
    print(f"[matrix] host={platform.node()} cpus={os.cpu_count()} "
          f"py={platform.python_version()} data={args.data} "
          f"src={src} runs_root={runs_root}", flush=True)
    if not todo:
        print("[matrix] nothing to do")
        return

    results = {}

    def run_one(j: dict) -> tuple:
        t0 = time.time()
        logp = logs_dir / f"{j['name']}.log"
        cmd = [sys.executable, str(src / "scripts" / "pku_robust.py"),
               "--exp", str(runs_root / j["name"]), "--arm", j["arm"], *j["args"]]
        with logp.open("a", encoding="utf-8") as lf:
            lf.write(f"\n[matrix] launch {time.strftime('%F %T')} {' '.join(cmd)}\n")
            lf.flush()
            rc = subprocess.call(cmd, cwd=str(src), stdout=lf, stderr=subprocess.STDOUT,
                                 env=env)
            # 裁定守则: 失败只允许原样重试一次 (代码/数据/协议/参数/种子均不改)
            if rc != 0:
                lf.write(f"[matrix] rc={rc} -> RETRY once, identical cmd "
                         f"{time.strftime('%F %T')}\n")
                lf.flush()
                rc = subprocess.call(cmd, cwd=str(src), stdout=lf,
                                     stderr=subprocess.STDOUT, env=env)
            lf.write(f"[matrix] finish {time.strftime('%F %T')} rc={rc} "
                     f"elapsed={round(time.time() - t0)}s\n")
        return j["name"], rc, round(time.time() - t0)

    with ThreadPoolExecutor(max_workers=args.max_parallel) as ex:
        futs = {ex.submit(run_one, j): j for j in todo}
        for f in as_completed(futs):
            name, rc, el = f.result()
            results[name] = rc
            print(f"[matrix] {'DONE' if rc == 0 else 'FAIL(rc=%d)' % rc} "
                  f"{name} {el}s", flush=True)

    failed = sorted(n for n, rc in results.items() if rc != 0)
    print(f"[matrix] FINISHED ok={len(results) - len(failed)} failed={len(failed)} "
          f"at={time.strftime('%F %T')}", flush=True)
    if failed:
        print("[matrix] FAILED:", *failed, sep="\n  ")
        sys.exit(1)


if __name__ == "__main__":
    main()
