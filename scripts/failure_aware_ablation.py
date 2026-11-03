"""Run the five *innovation* ablation arms on PKU mine-only windows.

This is deliberately separate from the frozen v2 search-strategy campaign.
It never calls the registered select, outer, or final holdout evaluators.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from certalpha.factor_search.failure_pipeline import (  # noqa: E402
    run_development_ablation, run_development_arm)
from certalpha.factor_search.failure_ablation import ARM_BY_NAME  # noqa: E402
from certalpha.factor_search.pku_failure_adapter import (  # noqa: E402
    MineOnlyFoldContext, PKUDevelopmentAdapter,
)

PROTOCOL = REPO / "profiles" / "pku_certalpha" / "failure_aware_experimental_v1.json"
SOURCE_FILES = (
    REPO / "certalpha/factor_search/failure_aware.py",
    REPO / "certalpha/factor_search/failure_pipeline.py",
    REPO / "certalpha/factor_search/failure_ablation.py",
    REPO / "certalpha/factor_search/pku_failure_adapter.py",
    REPO / "certalpha/factor_search/gp_ast.py",
    REPO / "certalpha/factor_search/v2_arms.py",
    Path(__file__),
)


def _source_hash() -> str:
    digest = hashlib.sha256()
    for path in SOURCE_FILES:
        digest.update(str(path.relative_to(REPO)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exploratory", action="store_true", required=True)
    parser.add_argument("--fold", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--seeds", type=str, default="42")
    parser.add_argument("--budget", type=int, default=20)
    parser.add_argument("--full-budget", type=int, default=5)
    parser.add_argument("--history", type=Path, action="append", default=[])
    parser.add_argument("--proposals", type=Path,
                        help="JSON list of website LLM proposals, shared by all arms")
    parser.add_argument("--collect-history", action="store_true",
                        help="collect one A-arm development ledger before C/D/E training")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    registered = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if registered.get("status") != "exploratory_runnable":
        raise RuntimeError("experimental protocol is not runnable")
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    if not seeds or args.budget <= 0 or not 0 <= args.full_budget <= args.budget:
        raise ValueError("invalid seeds or budget")
    proposals = (json.loads(args.proposals.read_text(encoding="utf-8"))
                 if args.proposals else [])
    if not isinstance(proposals, list) or any(
            not isinstance(p, dict) or not isinstance(p.get("expression"), str)
            or p.get("model") != "mimo-v2.6-flash" for p in proposals):
        raise ValueError("website proposals require expression and MiMo model provenance")
    import pku_factor_evaluate as fev

    close, lim, y5, valid, tradable, panel, vol_ter = fev.build_global()
    references = tuple(registered["novelty_reference"]["expressions"])
    fc = MineOnlyFoldContext(fev, args.fold, close, lim, y5, valid,
                             tradable, panel, vol_ter,
                             reference_expressions=references)
    data_hash = str(fev.tm.load_registered_parquet(
        fev.tm.DATA / "factory/candidates.parquet",
        columns=["data_hash"])["data_hash"].iloc[0])
    adapter = PKUDevelopmentAdapter(
        fc, fev, data_hash=data_hash,
        embargo_sessions=int(registered["mine_subwindows"]["embargo_trading_sessions"]),
        cheap_fraction=float(registered["mine_subwindows"]["cheap_fraction"]))
    scope = {"data_hash": data_hash,
             "protocol_sha16": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()[:16],
             "code_version": _source_hash(),
             "universe": "pku_csmar_training_mask",
             "date_range": [adapter.window_manifest["cheap_start"],
                            adapter.window_manifest["inner_end"]],
             "fold_id": f"fold{args.fold}",
             "evaluator_version": "pku_mine_split_experimental_v1",
             "window_manifest": adapter.window_manifest,
             "novelty_reference": registered["novelty_reference"],
             "outer_access_count": 0,
             "final_holdout_access_count": 0}
    common = dict(
        candidate_budget=args.budget, full_budget=args.full_budget,
        scope=scope, history_paths=args.history,
        minimum_legality=adapter.minimum_legality,
        cheap_evaluate=adapter.cheap_evaluate,
        full_evaluate=adapter.full_evaluate,
        strict_trust_gate=adapter.strict_trust_gate,
        proposal_expressions=proposals)
    if args.collect_history:
        if len(seeds) != 1 or args.history:
            raise ValueError("history collection needs one seed and no prior history")
        report = run_development_arm(
            ARM_BY_NAME["A_vanilla_gp"], seed=seeds[0],
            out_dir=args.out / "A_vanilla_gp" / f"seed{seeds[0]}",
            **common)
        print(json.dumps({"ledger": str(args.out / "A_vanilla_gp" /
                                         f"seed{seeds[0]}" / "candidate_ledger.jsonl"),
                          "attempts": report["attempts"],
                          "full_evaluations": report["full_evaluations"]},
                         ensure_ascii=False))
        return 0
    report = run_development_ablation(
        seeds=seeds, candidate_budget=args.budget,
        full_budget=args.full_budget, scope=scope,
        history_paths=args.history,
        minimum_legality=adapter.minimum_legality,
        cheap_evaluate=adapter.cheap_evaluate,
        full_evaluate=adapter.full_evaluate,
        strict_trust_gate=adapter.strict_trust_gate,
        proposal_expressions=proposals,
        out_root=args.out)
    print(json.dumps({"report": str(args.out / "development_ablation.json"),
                      "claim_scope": report["claim_scope"],
                      "runs": len(report["runs"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
