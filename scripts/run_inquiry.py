"""Local research worker. Request text is read from disk, never from the command line."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from certalpha.inquiry import execute_study
from certalpha.inquiry_design import Halt
from certalpha.factor_diagnostics import BUY, SELL, H, K
from certalpha.search_evidence_journal import SearchEvidenceJournal
from run_autoresearch_v2 import active_model, period, inputs, sha, P, PROTOCOL


def main(out):
    request = json.loads((out / "question.json").read_bytes())
    try:
        modules = ("inquiry", "inquiry_design", "factor_diagnostics", "factor_repair",
                   "autonomous_research", "research_contract", "bounded_factor_research",
                   "prescreen", "panel_loader", "orchestrator", "search_evidence_journal",
                   "task_llm", "llm_adapter", "autoresearch_trace", "holdout")
        files = [Path(__file__), ROOT/"scripts/run_autoresearch_v2.py",
                 ROOT/"scripts/run_bounded_factor_research.py", ROOT/"scripts/run_branch_ablation.py"]
        files += [ROOT/"certalpha"/(name+".py") for name in modules]
        binding = dict(panel=P.name, universe=PROTOCOL["universe"], files=inputs(),
                       code={file.relative_to(ROOT).as_posix():sha(file) for file in files},
                       top=K, holding=H, buy=BUY, sell=SELL, warmup=120,
                       execution="下一交易日开盘，第五日收盘。未买入保留现金，无法退出则剔除该配对周期。",
                       blend="60 日趋势与研究信号各占一半")
        def load(dates):
            if inputs() != binding["files"]:
                raise Halt("数据指纹发生变化，中止研究")
            return period(dates)
        execute_study(out, request, binding, load,
                      lambda:active_model(out, request["provider"], selected=request["model"]))
    except Exception as exc:
        if not (out/"events.jsonl").exists():
            log = SearchEvidenceJournal(out/"events.jsonl", binding=dict(
                family=request["family"], question=request["question"], model=request["model"]))
            log.append("ERROR", dict(reason="输入数据或代码指纹校验失败", error=type(exc).__name__))
            log.close()
            with (out/"summary.json").open("x", encoding="utf8") as f:
                json.dump({"tail":log.previous}, f)
        raise


def check_coverage(out):
    """Bind a separate after-the-fact availability check to an unmodified stopped ledger."""
    from datetime import datetime, timezone
    from certalpha.inquiry import view
    from certalpha.inquiry_design import DISCOVERY, coverage
    from certalpha.search_evidence_journal import digest
    data = view(out, False)
    header = data["events"][0]["data"]
    if (not data["verified"] or data["state"] != "stopped"
            or header["discovery"] != DISCOVERY or header["files"] != inputs()
            or any(e["kind"]=="REGISTER" for e in data["events"])):
        raise ValueError("only an unchanged pre-registration stop can receive an availability check")
    record = dict(at=datetime.now(timezone.utc).isoformat(), tail=data["events"][-1]["hash"],
                  files=digest(header["files"]), code=sha(ROOT/"certalpha/inquiry_design.py"),
                  cells=coverage(period(DISCOVERY), header["family"]))
    with (out/"coverage_check.json").open("x", encoding="utf8") as f:
        json.dump(dict(record=record,hash=digest(record)), f, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--check-coverage":
        from certalpha.autoresearch_web import folder
        check_coverage(folder(sys.argv[2]))
    elif len(sys.argv)==2:
        main(Path(sys.argv[1]))
    else:
        raise SystemExit("expected a study directory or --check-coverage and a study ID")
