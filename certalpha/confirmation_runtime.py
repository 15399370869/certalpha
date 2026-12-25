"""Strict confirmation-track runtime checks and immutable result sealing.

Only the independent confirmation worker should call these functions.  The web
server may enqueue a frozen contract, but it cannot substitute request fields
for contract fields or relabel an exploratory artifact as confirmed evidence.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

from . import dual_track
from .run_fingerprint import verify_run_certificate

SEALED_RESULT = "sealed_confirmation_result_v1.json"


class ConfirmationRuntimeError(RuntimeError):
    pass


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _is_sha256(value: Any) -> bool:
    text = str(value or "").lower()
    return len(text) == 64 and all(ch in "0123456789abcdef" for ch in text)


def runtime_protocol(contract: Mapping[str, Any]) -> dict:
    """Materialize the exact configuration the confirm executor must use.

    This closes the gap where a contract mentioned costs, preprocessing or a
    seed but the worker silently ran the current defaults.  The projection is
    independently rebuilt both before queueing and inside the worker.
    """
    from .holdout import DEFAULT_HOLDOUT_START
    from .orchestrator import config_from_profile

    execution = contract.get("execution")
    profile = str(execution.get("profile") if isinstance(execution, Mapping)
                  else "")
    if profile not in ("confirmation_pit_strict",
                        "confirmation_snapshot_padded"):
        raise ConfirmationRuntimeError(
            "execution.profile 必须是显式 confirmation profile，禁止旧别名或自动降级")
    cfg = config_from_profile(profile, holdout_start=DEFAULT_HOLDOUT_START)
    return {
        "schema": "certalpha-confirm-runtime-protocol-v2",
        "statistical_acceptance": {
            "segment_test": "Newey-West HAC, min 60 observations per segment",
            "multiple_testing": "Bonferroni FWER <= 0.05; BH reported separately",
            "net_return_test": "one-sided HAC alpha=0.05",
            "campaign": "all registered trials, reconciled net journals, exact current-run binding",
            "reality_check_alpha": 0.05,
            "independent_confirmation": "separate holdout and provenance checks required",
        },
        "profile": profile,
        "holdout_start": DEFAULT_HOLDOUT_START,
        "label_definition": {
            "type": "next_5d_ret_rank", "horizon": 5,
            "timing": "next_open",
        },
        "preprocessing": {
            "neutralize_amount": bool(cfg.neutralize_amount),
            "winsorize": bool(cfg.winsorize),
            "winsorize_lower": float(cfg.winsorize_lower),
            "winsorize_upper": float(cfg.winsorize_upper),
        },
        "cost_tradability": {
            "tradability_filter": bool(cfg.tradability_filter),
            "tradability_exit": bool(cfg.tradability_exit),
            "cost_model": bool(cfg.cost_model),
            "cost_base_bps": float(cfg.cost_base_bps),
            "cost_spread_bps": float(cfg.cost_spread_bps),
            "cost_commission_bps": float(cfg.cost_commission_bps),
            "cost_stamp_bps": float(cfg.cost_stamp_bps),
            "liquidity_filter": bool(cfg.liquidity_filter),
            "min_amount": float(cfg.min_amount),
            "use_universe_mask": bool(cfg.use_universe_mask),
            "universe_type": str(cfg.universe_type),
            "fwd_timing": str(cfg.fwd_timing),
        },
        "metrics_thresholds": {
            "dsr_pass": float(cfg.dsr_pass),
            "holdout_min_abs_ic": float(cfg.holdout_min_abs_ic),
            "prescreen": asdict(cfg.prescreen),
        },
        "search_controls": {
            "param_family": bool(cfg.param_family),
            "spec_grid": bool(cfg.spec_grid),
            "spec_grid_min_direction_share": float(
                cfg.spec_grid_min_direction_share),
            "require_full_pipeline_lookahead": bool(
                cfg.require_full_pipeline_lookahead),
        },
        "random_seed": int(cfg.seed),
    }


def runtime_protocol_sha256(contract: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(runtime_protocol(contract)).encode("utf-8")).hexdigest()


def bind_runtime_protocol(contract: dict) -> dict:
    """Fill missing runtime declarations and reject any contradictory values."""
    plan = runtime_protocol(contract)
    declarations = {
        "label_definition": plan["label_definition"],
        "preprocessing": plan["preprocessing"],
        "cost_tradability": plan["cost_tradability"],
        "metrics_thresholds": plan["metrics_thresholds"],
        "random_seed": plan["random_seed"],
    }
    for key, expected in declarations.items():
        if key in contract and contract[key] not in (None, "", {}, []):
            if _canonical(contract[key]) != _canonical(expected):
                raise ConfirmationRuntimeError(
                    f"合同 {key} 与 execution.profile 的真实运行配置冲突")
        contract[key] = expected
    execution = contract.setdefault("execution", {})
    expected_sha = runtime_protocol_sha256(contract)
    cited = str(execution.get("runtime_protocol_sha256") or "")
    if cited and cited != expected_sha:
        raise ConfirmationRuntimeError("execution.runtime_protocol_sha256 已过期或不符")
    execution["runtime_protocol_sha256"] = expected_sha
    return plan


def _inside(root: Path, relative: Any, *, name: str) -> Path:
    text = str(relative or "").replace("\\", "/")
    p = Path(text)
    if not text or p.is_absolute() or ".." in p.parts:
        raise ConfirmationRuntimeError(f"{name} 必须是项目内相对路径")
    target = (root / p).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ConfirmationRuntimeError(f"{name} 越出项目根")
    return target


def strict_contract_issues(contract: Mapping[str, Any]) -> list[str]:
    issues: list[str] = []
    execution = contract.get("execution")
    if not isinstance(execution, Mapping):
        issues.append("execution")
    else:
        for key in ("data_source", "universe", "start_date", "end_date",
                    "profile", "runtime_protocol_sha256"):
            if not str(execution.get(key) or "").strip():
                issues.append(f"execution.{key}")
        if execution.get("mode") != "confirm":
            issues.append("execution.mode=confirm")
    fps = contract.get("fingerprints")
    if not isinstance(fps, Mapping):
        issues.append("fingerprints")
    else:
        for key in ("certificate_path", "data_root"):
            if not str(fps.get(key) or "").strip():
                issues.append(f"fingerprints.{key}")
    auth = contract.get("holdout_authorization")
    if not isinstance(auth, Mapping):
        issues.append("holdout_authorization")
    else:
        if not isinstance(auth.get("protocol"), Mapping):
            issues.append("holdout_authorization.protocol")
        if not str(auth.get("ledger_path") or "").strip():
            issues.append("holdout_authorization.ledger_path")
    if not isinstance(contract.get("knowledge_model"), Mapping):
        issues.append("knowledge_model")
    knowledge_context = contract.get("knowledge_context")
    paper_ids = {
        str(c.get("paper_id") or "").strip()
        for c in ((contract.get("knowledge_model") or {}).get("claims") or [])
        if isinstance(c, Mapping)
        and c.get("claim_type") in ("PAPER_EXPLICIT", "PAPER_DERIVED")
    }
    paper_ids.discard("")
    paper_claim_ids = {
        str(c.get("claim_id") or "").strip()
        for c in ((contract.get("knowledge_model") or {}).get("claims") or [])
        if isinstance(c, Mapping)
        and c.get("claim_type") in ("PAPER_EXPLICIT", "PAPER_DERIVED")
    }
    paper_claim_ids.discard("")
    if not isinstance(knowledge_context, Mapping):
        issues.append("knowledge_context")
    else:
        if not isinstance(knowledge_context.get("page_stores"), Mapping):
            issues.append("knowledge_context.page_stores")
        if not isinstance(knowledge_context.get("nli_models"), Mapping):
            issues.append("knowledge_context.nli_models")
        if not str(knowledge_context.get("human_review_ledger") or "").strip():
            issues.append("knowledge_context.human_review_ledger")
        if not _is_sha256(knowledge_context.get("human_review_ledger_head_sha256")):
            issues.append("knowledge_context.human_review_ledger_head_sha256")
        if paper_ids:
            claim_proofs = knowledge_context.get("claim_review_proofs")
            if not isinstance(claim_proofs, Mapping):
                issues.append("knowledge_context.claim_review_proofs")
            else:
                for claim_id in sorted(paper_claim_ids):
                    proof = claim_proofs.get(claim_id)
                    if not isinstance(proof, Mapping):
                        issues.append(
                            f"knowledge_context.claim_review_proofs[{claim_id}]")
                        continue
                    for key in (
                            "claim_review_key", "review_event_sha256",
                            "review_proof_sha256"):
                        if not _is_sha256(proof.get(key)):
                            issues.append(
                                f"knowledge_context.claim_review_proofs[{claim_id}].{key}")
            method_specs = knowledge_context.get("method_specs")
            if not isinstance(method_specs, Mapping):
                issues.append("knowledge_context.method_specs")
            else:
                for paper_id in sorted(paper_ids):
                    if not str(method_specs.get(paper_id) or "").strip():
                        issues.append(f"knowledge_context.method_specs[{paper_id}]")
            if not str(knowledge_context.get("method_spec_review_ledger") or "").strip():
                issues.append("knowledge_context.method_spec_review_ledger")
            if not _is_sha256(
                    knowledge_context.get("method_spec_review_ledger_head_sha256")):
                issues.append(
                    "knowledge_context.method_spec_review_ledger_head_sha256")
            proofs = knowledge_context.get("method_spec_review_proofs")
            if not isinstance(proofs, Mapping):
                issues.append("knowledge_context.method_spec_review_proofs")
            else:
                for paper_id in sorted(paper_ids):
                    proof = proofs.get(paper_id)
                    if not isinstance(proof, Mapping):
                        issues.append(
                            f"knowledge_context.method_spec_review_proofs[{paper_id}]")
                        continue
                    for key in ("review_event_sha256", "review_proof_sha256"):
                        if not _is_sha256(proof.get(key)):
                            issues.append(
                                f"knowledge_context.method_spec_review_proofs[{paper_id}].{key}")
    try:
        from .active_evidence import confirmation_evidence
        confirmation_evidence(contract)
    except (OSError, TypeError, ValueError) as exc:
        issues.append(f"evidence_refs({exc})")
    return issues


def verify_contract_knowledge_model(contract: Mapping[str, Any],
                                    repo_root: Path) -> dict:
    """Validate provenance from files frozen into the confirmation contract."""
    from .finance_nli import verify_model_artifact, verify_model_prediction
    from .knowledge_model import (PAPER_TYPES, read_claim_reviews,
                                  validate_knowledge_model)
    from .paper_method_spec import (read_method_spec_reviews,
                                    read_paper_method_spec,
                                    validate_paper_method_spec)
    from .method_alignment import build_method_alignment_report

    context = contract["knowledge_context"]
    page_stores: dict[str, Path] = {}
    for paper_id, relative in context["page_stores"].items():
        key = str(paper_id or "").strip()
        if not key:
            raise ConfirmationRuntimeError("knowledge_context paper_id 不能为空")
        page_stores[key] = _inside(
            repo_root, relative, name=f"knowledge_context.page_stores[{key}]")
    review_path = _inside(
        repo_root, context["human_review_ledger"],
        name="knowledge_context.human_review_ledger")
    model_verifications: dict[str, dict] = {}
    method_spec_reports: dict[str, dict] = {}
    method_specs_loaded: dict[str, dict] = {}
    try:
        for claim in contract["knowledge_model"].get("claims", []):
            if not isinstance(claim, Mapping) or claim.get("claim_type") not in PAPER_TYPES:
                continue
            model_output = ((claim.get("financial_nli") or {}).get("model_output") or {})
            model_id = str(model_output.get("model_id") or "")
            relative = context["nli_models"].get(model_id)
            if not relative:
                raise ValueError(f"finance NLI model path missing for {model_id!r}")
            model_path = _inside(
                repo_root, relative, name=f"knowledge_context.nli_models[{model_id}]")
            model_verifications[model_id] = verify_model_artifact(
                model_path, expected_model_id=model_id,
                expected_sha256=str(model_output.get("model_sha256") or ""))
            verify_model_prediction(
                model_path, premise=str(claim.get("quote") or ""),
                hypothesis=str(claim.get("claim_text") or ""),
                cited_output=model_output)
        claim_review_state = read_claim_reviews(review_path)
        if claim_review_state.get("head_sha256") != str(
                context.get("human_review_ledger_head_sha256") or ""):
            raise ValueError("claim review ledger head differs from frozen contract")
        reviews = claim_review_state["latest"]
        report = validate_knowledge_model(
            contract["knowledge_model"],
            expression=str(contract.get("expression") or ""),
            page_stores=page_stores,
            human_reviews=reviews,
        )
        paper_claim_reports = {
            str(row.get("claim_id") or ""): row
            for row in report.get("claim_reports", [])
            if isinstance(row, Mapping)
            and row.get("claim_type") in PAPER_TYPES
        }
        for claim in contract["knowledge_model"].get("claims", []):
            if (not isinstance(claim, Mapping)
                    or claim.get("claim_type") not in PAPER_TYPES):
                continue
            claim_id = str(claim.get("claim_id") or "")
            claim_report = paper_claim_reports[claim_id]
            if claim_report.get("review_ledger_head_sha256") != str(
                    context.get("human_review_ledger_head_sha256") or ""):
                raise ValueError(
                    f"claim review proof ledger head mismatch for {claim_id}")
            frozen_proof = context["claim_review_proofs"][claim_id]
            for key in (
                    "claim_review_key", "review_event_sha256",
                    "review_proof_sha256"):
                if claim_report.get(key) != frozen_proof.get(key):
                    raise ValueError(
                        f"claim review proof mismatch for {claim_id}: {key}")
        paper_ids = {
            str(c.get("paper_id") or "").strip()
            for c in contract["knowledge_model"].get("claims", [])
            if isinstance(c, Mapping) and c.get("claim_type") in PAPER_TYPES
        }
        if paper_ids:
            method_review_path = _inside(
                repo_root, context["method_spec_review_ledger"],
                name="knowledge_context.method_spec_review_ledger")
            method_review_state = read_method_spec_reviews(method_review_path)
            if method_review_state.get("head_sha256") != str(
                    context.get("method_spec_review_ledger_head_sha256") or ""):
                raise ValueError(
                    "method-spec review ledger head differs from frozen contract")
            method_reviews = method_review_state
            for paper_id in sorted(paper_ids):
                spec_path = _inside(
                    repo_root, context["method_specs"][paper_id],
                    name=f"knowledge_context.method_specs[{paper_id}]")
                spec = read_paper_method_spec(spec_path)
                method_specs_loaded[paper_id] = spec
                if spec.get("paper_id") != paper_id:
                    raise ValueError(f"method spec paper_id mismatch for {paper_id}")
                claim_hashes = {
                    str(c.get("pdf_sha256") or "")
                    for c in contract["knowledge_model"].get("claims", [])
                    if isinstance(c, Mapping) and c.get("paper_id") == paper_id
                }
                if claim_hashes != {str(spec.get("pdf_sha256") or "")}:
                    raise ValueError(f"method spec PDF hash mismatch for {paper_id}")
                method_spec_reports[paper_id] = validate_paper_method_spec(
                    spec, page_store=page_stores[paper_id],
                    human_reviews=method_reviews, require_human_approval=True)
                if not method_spec_reports[paper_id].get("ok"):
                    raise ValueError(
                        f"method spec not approved for {paper_id}: "
                        f"{method_spec_reports[paper_id].get('errors')}")
                frozen_proof = context["method_spec_review_proofs"][paper_id]
                for key in ("review_event_sha256", "review_proof_sha256"):
                    if method_spec_reports[paper_id].get(key) != frozen_proof.get(key):
                        raise ValueError(
                            f"method spec review proof mismatch for {paper_id}: {key}")
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        raise ConfirmationRuntimeError(
            f"知识来源合同不可核验: {type(exc).__name__}: {exc}") from None
    if not report.get("ok"):
        raise ConfirmationRuntimeError(
            f"知识来源合同未通过: status={report.get('status')} "
            f"errors={report.get('errors')}")
    method_alignment_report = build_method_alignment_report(
        knowledge_model=contract["knowledge_model"],
        knowledge_report=report,
        method_specs=method_specs_loaded,
        method_spec_reports=method_spec_reports,
    )
    return {"report": report, "page_stores": page_stores,
            "human_review_ledger": review_path,
            "human_review_ledger_head_sha256": claim_review_state["head_sha256"],
            "nli_models": model_verifications,
            "method_spec_reports": method_spec_reports,
            "method_alignment_report": method_alignment_report}


def verify_contract_fingerprints(contract: Mapping[str, Any], repo_root: Path) -> dict:
    if "prescreen_source" in contract:
        from .validation_center import verify_source
        try:
            verify_source(contract, repo_root / "certalpha_runs/workspace")
        except (OSError, ValueError, KeyError, TypeError, SyntaxError, AttributeError):
            raise ConfirmationRuntimeError("预筛报告缺失或已发生变更") from None
    issues = strict_contract_issues(contract)
    if issues:
        raise ConfirmationRuntimeError(f"严格确证合同缺字段: {issues}")
    plan = runtime_protocol(contract)
    expected_runtime_sha = hashlib.sha256(
        _canonical(plan).encode("utf-8")).hexdigest()
    if contract["execution"].get("runtime_protocol_sha256") != expected_runtime_sha:
        raise ConfirmationRuntimeError("冻结运行协议与当前执行 profile 不一致")
    for key in ("label_definition", "preprocessing", "cost_tradability",
                "metrics_thresholds", "random_seed"):
        if _canonical(contract.get(key)) != _canonical(plan[key]):
            raise ConfirmationRuntimeError(f"合同 {key} 与冻结运行协议不一致")
    fps = contract["fingerprints"]
    cert_path = _inside(repo_root, fps["certificate_path"], name="certificate_path")
    data_root = _inside(repo_root, fps["data_root"], name="data_root")
    try:
        certificate = json.loads(cert_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfirmationRuntimeError(
            f"冻结指纹证书不可读: {type(exc).__name__}") from None
    checked = verify_run_certificate(
        repo_root, data_root, certificate,
        current_protocol=certificate.get("protocol", {}).get("payload"),
    )
    if not checked.get("passed"):
        raise ConfirmationRuntimeError(
            f"冻结代码/数据/协议已漂移: {checked.get('errors')}")
    expected = {
        "code_sha256": certificate["code"]["root_sha256"],
        "input_sha256": certificate["data"]["root_sha256"],
        "protocol_sha256": certificate["protocol"]["root_sha256"],
        # 旧合同键 config_sha256 升格为完整 run root，兼容原 14 字段名称。
        "config_sha256": certificate["run_root_sha256"],
    }
    for key, value in expected.items():
        if str(fps.get(key) or "") != value:
            raise ConfirmationRuntimeError(
                f"合同 fingerprints.{key} 与证书不符")
    knowledge = verify_contract_knowledge_model(contract, repo_root)
    return {"certificate": certificate, "verification": checked,
            "certificate_path": cert_path, "data_root": data_root,
            "live_fingerprints": expected, "runtime_protocol": plan,
            "runtime_protocol_sha256": expected_runtime_sha,
            "knowledge_verification": knowledge["report"],
            "knowledge_page_stores": knowledge["page_stores"],
            "knowledge_review_ledger": knowledge["human_review_ledger"],
            "knowledge_nli_models": knowledge["nli_models"],
            "knowledge_method_spec_reports": knowledge["method_spec_reports"],
            "knowledge_method_alignment_report": knowledge["method_alignment_report"]}


def load_and_verify_job(job_path: str | os.PathLike[str], *, repo_root: Path) -> tuple[dict, dict]:
    path = Path(job_path)
    try:
        job = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfirmationRuntimeError(f"确证任务封套不可读: {type(exc).__name__}") from None
    required = {"schema", "run_id", "hyp_id", "contract_sha256",
                "registry_path", "workdir"}
    if not isinstance(job, dict) or not required.issubset(job):
        raise ConfirmationRuntimeError("确证任务封套字段不完整")
    if job.get("schema") != "certalpha-confirmation-job-v1":
        raise ConfirmationRuntimeError("确证任务封套 schema 不支持")
    if Path(args_job := str(job_path)).resolve().parent != Path(
            str(job["workdir"])).resolve():
        raise ConfirmationRuntimeError("workdir 必须等于不可变任务封套所在目录")
    registry = _inside(repo_root, job["registry_path"], name="registry_path")
    contract = dual_track.frozen_contract(
        str(job["hyp_id"]), str(job["contract_sha256"]),
        registry_path=str(registry), strict_run_id=True)
    if str(contract.get("run_id")) != str(job["run_id"]):
        raise ConfirmationRuntimeError("任务 run_id 与冻结合同不符")
    entry = dual_track.confirmation_entry(str(job["run_id"]), registry_path=str(registry))
    if entry.get("hyp_id") != job["hyp_id"] \
            or entry.get("contract_sha256") != job["contract_sha256"]:
        raise ConfirmationRuntimeError("确证入口事件与任务封套不符")
    fp = verify_contract_fingerprints(contract, repo_root)
    return job, {"contract": contract, "registry": registry, **fp}


def write_job_exclusive(path: Path, job: Mapping[str, Any]) -> None:
    """Create an immutable queue envelope; an existing run ID is never replaced."""
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = (json.dumps(dict(job), ensure_ascii=False, sort_keys=True,
                       separators=(",", ":")) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    try:
        offset = 0
        while offset < len(blob):
            offset += os.write(fd, blob[offset:])
        os.fsync(fd)
    finally:
        os.close(fd)
    try:
        os.chmod(path, stat.S_IREAD)
    except OSError:
        pass


def seal_result_exclusive(run_dir: Path, payload: Mapping[str, Any]) -> tuple[Path, str]:
    """Write one result version using O_EXCL and return its byte hash."""
    out = Path(run_dir) / SEALED_RESULT
    blob = (json.dumps(dict(payload), ensure_ascii=False, sort_keys=True,
                       separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
    digest = hashlib.sha256(blob).hexdigest()
    # On Windows text mode translates LF to CRLF after the digest was computed.
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    fd = os.open(out, flags, 0o444)
    try:
        offset = 0
        while offset < len(blob):
            offset += os.write(fd, blob[offset:])
        os.fsync(fd)
    finally:
        os.close(fd)
    try:
        os.chmod(out, stat.S_IREAD)
    except OSError:
        pass
    return out, digest
