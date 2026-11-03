"""Hash-bound, reviewable method specifications for papers in the RAG store.

The extractor is deliberately conservative.  It may copy a short, exact
sentence or a normalized keyword only when that value is bound to an exact
PDF page slice.  Anything it cannot support is recorded as ``NOT_STATED`` or
an empty list; the model is never allowed to fill gaps from general knowledge.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, TextIO

from .knowledge_model import read_pdf_page_store
from .task_control import file_lock

SCHEMA = "certalpha-paper-method-spec-v1"
REVIEW_SCHEMA = "certalpha-paper-method-spec-review-v1"
NOT_STATED = "NOT_STATED"

SCALAR_FIELDS = (
    "research_question", "asset_class", "universe", "sample_period",
    "prediction_target", "horizon", "model", "loss_function",
    "training_scheme", "portfolio_construction", "cost_assumptions",
)
LIST_FIELDS = (
    "features", "formulas", "evaluation_metrics", "failure_conditions",
)
METHOD_FIELDS = SCALAR_FIELDS + LIST_FIELDS
REVIEW_STATUSES = ("PENDING", "HUMAN_APPROVED", "HUMAN_REJECTED", "NEEDS_REVISION")
EXTRACTION_STATUSES = ("EMPTY", "PARTIAL", "COMPLETE")
INFERENCE_TYPES = (
    "EXACT_SOURCE_SENTENCE", "NORMALIZED_EXACT_KEYWORD", "EXACT_FORMULA_TEXT",
)
INTERACTIVE_AUTHORIZATION = "INTERACTIVE_HUMAN"
INTERACTIVE_AUTH_VERSION = "TTY_CHALLENGE_V1"
REVIEW_AUTH_KEY_ENV = "CERTALPHA_METHOD_REVIEW_KEY"
_AUTHORIZATION_MAX_AGE_NS = 15 * 60 * 1_000_000_000
_USED_AUTHORIZATION_TOKENS: set[str] = set()


@dataclass(frozen=True)
class InteractiveReviewAuthorization:
    """Short-lived, process-local proof that a TTY challenge was completed.

    The token is minted only after the challenge. Its HMAC signature is also
    persisted in the ledger, so a later confirmation worker holding the same
    external key can verify the authorization without trusting ``reviewer``.
    """

    payload: Mapping[str, Any]
    token: str


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _is_sha256(value: Any) -> bool:
    text = str(value or "").lower()
    return len(text) == 64 and all(ch in "0123456789abcdef" for ch in text)


def method_spec_sha256(spec: Mapping[str, Any]) -> str:
    payload = {k: v for k, v in spec.items() if k != "spec_sha256"}
    return hashlib.sha256(_canonical(payload)).hexdigest()


def method_spec_review_key(spec: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical({
        "schema": spec.get("schema"),
        "paper_id": spec.get("paper_id"),
        "pdf_sha256": spec.get("pdf_sha256"),
        "spec_sha256": spec.get("spec_sha256"),
    })).hexdigest()


def _event_hash(event: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(
        {k: v for k, v in event.items()
         if k != "event_sha256" and not str(k).startswith("_")})).hexdigest()


def method_spec_review_challenge(spec: Mapping[str, Any], *, reviewer: str,
                                 decision: str, nonce: str) -> str:
    """Return the exact phrase a reviewer must retype in an interactive TTY."""
    if decision not in REVIEW_STATUSES[1:]:
        raise ValueError("method-spec review decision is invalid")
    reviewer = str(reviewer or "").strip()
    nonce = str(nonce or "").strip()
    if not reviewer:
        raise ValueError("reviewer is required")
    if not nonce:
        raise ValueError("review challenge nonce is required")
    return (
        f"CONFIRM {decision} {method_spec_review_key(spec)[:16]} "
        f"{str(spec.get('pdf_sha256') or '')[:16]} "
        f"{str(spec.get('spec_sha256') or '')[:16]} {nonce}"
    )


def _authorization_binding(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(payload)).hexdigest()


def _review_authorization_key(*, required: bool) -> bytes | None:
    value = os.environ.get(REVIEW_AUTH_KEY_ENV, "")
    if len(value.encode("utf-8")) < 32:
        if required:
            raise RuntimeError(
                f"{REVIEW_AUTH_KEY_ENV} must be set to an external secret "
                "containing at least 32 UTF-8 bytes")
        return None
    return value.encode("utf-8")


def _authorization_token(payload: Mapping[str, Any]) -> str:
    key = _review_authorization_key(required=True)
    assert key is not None
    return hmac.new(key, _canonical(payload),
                    hashlib.sha256).hexdigest()


def _stored_authorization_signature_valid(event: Mapping[str, Any]) -> bool:
    key = _review_authorization_key(required=False)
    signature = str(event.get("authorization_signature") or "")
    if key is None or not _is_sha256(signature):
        return False
    fields = (
        "authorization", "authorization_version", "paper_id",
        "method_spec_review_key", "pdf_sha256", "spec_sha256", "reviewer",
        "decision", "challenge_sha256", "nonce_sha256", "issued_at_ns",
    )
    payload = {field: event.get(field) for field in fields}
    expected = hmac.new(key, _canonical(payload), hashlib.sha256).hexdigest()
    return hmac.compare_digest(signature, expected)


def request_interactive_method_spec_review_authorization(
        spec: Mapping[str, Any], *, reviewer: str, decision: str,
        input_stream: TextIO | None = None,
        output_stream: TextIO | None = None) -> InteractiveReviewAuthorization:
    """Require an exact, spec-bound confirmation phrase on a real TTY.

    ``input_stream`` and ``output_stream`` exist for deterministic tests. They
    must still identify themselves as TTYs, so redirected stdin/stdout and
    unattended jobs fail closed.
    """
    input_stream = input_stream or sys.stdin
    output_stream = output_stream or sys.stdout
    if not (callable(getattr(input_stream, "isatty", None))
            and input_stream.isatty()
            and callable(getattr(output_stream, "isatty", None))
            and output_stream.isatty()):
        raise RuntimeError(
            "interactive TTY is required for a trusted method-spec review")
    _review_authorization_key(required=True)
    nonce = secrets.token_hex(6)
    phrase = method_spec_review_challenge(
        spec, reviewer=reviewer, decision=decision, nonce=nonce)
    output_stream.write(
        "\nTrusted review requires an exact, spec-bound confirmation.\n"
        "Retype the following line exactly (Ctrl+C to abort):\n"
        f"{phrase}\n> ")
    output_stream.flush()
    entered = input_stream.readline()
    if entered == "":
        raise RuntimeError("interactive review input closed before confirmation")
    if entered.rstrip("\r\n") != phrase:
        raise ValueError("interactive review challenge did not match")
    payload = {
        "authorization": INTERACTIVE_AUTHORIZATION,
        "authorization_version": INTERACTIVE_AUTH_VERSION,
        "paper_id": str(spec.get("paper_id") or ""),
        "method_spec_review_key": method_spec_review_key(spec),
        "pdf_sha256": str(spec.get("pdf_sha256") or ""),
        "spec_sha256": str(spec.get("spec_sha256") or ""),
        "reviewer": str(reviewer).strip(),
        "decision": decision,
        "challenge_sha256": hashlib.sha256(
            phrase.encode("utf-8")).hexdigest(),
        "nonce_sha256": hashlib.sha256(nonce.encode("utf-8")).hexdigest(),
        "issued_at_ns": time.time_ns(),
    }
    return InteractiveReviewAuthorization(
        payload=payload, token=_authorization_token(payload))


def _verify_interactive_authorization(
        authorization: InteractiveReviewAuthorization | None,
        spec: Mapping[str, Any], *, reviewer: str, decision: str) -> dict:
    if not isinstance(authorization, InteractiveReviewAuthorization):
        raise ValueError("trusted review requires interactive TTY authorization")
    payload = dict(authorization.payload)
    if not hmac.compare_digest(
            str(authorization.token), _authorization_token(payload)):
        raise ValueError("interactive review authorization signature invalid")
    if authorization.token in _USED_AUTHORIZATION_TOKENS:
        raise ValueError("interactive review authorization already consumed")
    expected = {
        "authorization": INTERACTIVE_AUTHORIZATION,
        "authorization_version": INTERACTIVE_AUTH_VERSION,
        "paper_id": str(spec.get("paper_id") or ""),
        "method_spec_review_key": method_spec_review_key(spec),
        "pdf_sha256": str(spec.get("pdf_sha256") or ""),
        "spec_sha256": str(spec.get("spec_sha256") or ""),
        "reviewer": str(reviewer).strip(),
        "decision": decision,
    }
    if any(payload.get(key) != value for key, value in expected.items()):
        raise ValueError(
            "interactive review authorization is not bound to this decision")
    issued = payload.get("issued_at_ns")
    now = time.time_ns()
    if (not isinstance(issued, int) or issued > now
            or now - issued > _AUTHORIZATION_MAX_AGE_NS):
        raise ValueError("interactive review authorization expired")
    for field in ("challenge_sha256", "nonce_sha256"):
        if not _is_sha256(payload.get(field)):
            raise ValueError(f"interactive review authorization {field} invalid")
    return payload


def _review_event_authorization_trusted(event: Mapping[str, Any],
                                        spec: Mapping[str, Any]) -> bool:
    if (event.get("authorization") != INTERACTIVE_AUTHORIZATION
            or event.get("authorization_version") != INTERACTIVE_AUTH_VERSION):
        return False
    if (event.get("method_spec_review_key") != method_spec_review_key(spec)
            or event.get("paper_id") != str(spec.get("paper_id") or "")
            or event.get("pdf_sha256") != str(spec.get("pdf_sha256") or "")
            or event.get("spec_sha256") != str(spec.get("spec_sha256") or "")):
        return False
    fields = (
        "authorization", "authorization_version", "paper_id",
        "method_spec_review_key", "pdf_sha256", "spec_sha256", "reviewer",
        "decision", "challenge_sha256", "nonce_sha256", "issued_at_ns",
    )
    payload = {field: event.get(field) for field in fields}
    return bool(
        _is_sha256(event.get("challenge_sha256"))
        and _is_sha256(event.get("nonce_sha256"))
        and _is_sha256(event.get("challenge_binding_sha256"))
        and hmac.compare_digest(
            str(event.get("challenge_binding_sha256")),
            _authorization_binding(payload))
        and _stored_authorization_signature_valid(event)
        and event.get("event_sha256") == _event_hash(event)
    )


def read_method_spec_reviews(path: str | Path) -> dict:
    ledger = Path(path)
    rows = []
    if ledger.is_file():
        rows = [json.loads(line) for line in ledger.read_text(
            encoding="utf-8").splitlines() if line.strip()]
    prev = "0" * 64
    latest: dict[str, dict] = {}
    trusted_events = 0
    untrusted_interactive_events = 0
    for seq, row in enumerate(rows, 1):
        if (row.get("schema") != REVIEW_SCHEMA or row.get("seq") != seq
                or row.get("prev_sha256") != prev
                or row.get("event_sha256") != _event_hash(row)):
            raise ValueError("paper method-spec review ledger hash chain invalid")
        prev = row["event_sha256"]
        latest[str(row.get("method_spec_review_key") or "")] = row
        if row.get("authorization") == INTERACTIVE_AUTHORIZATION:
            fields = (
                "authorization", "authorization_version", "paper_id",
                "method_spec_review_key", "pdf_sha256", "spec_sha256",
                "reviewer", "decision", "challenge_sha256", "nonce_sha256",
                "issued_at_ns",
            )
            payload = {field: row.get(field) for field in fields}
            if (row.get("authorization_version") != INTERACTIVE_AUTH_VERSION
                    or not _is_sha256(row.get("challenge_sha256"))
                    or not _is_sha256(row.get("nonce_sha256"))
                    or row.get("challenge_binding_sha256")
                    != _authorization_binding(payload)):
                raise ValueError(
                    "paper method-spec review authorization binding invalid")
            if _stored_authorization_signature_valid(row):
                trusted_events += 1
            else:
                untrusted_interactive_events += 1
    latest_with_proof = {
        key: {**row, "_ledger_head_sha256": prev}
        for key, row in latest.items()
    }
    return {"valid": True, "events": len(rows),
            "trusted_events": trusted_events,
            "untrusted_interactive_events": untrusted_interactive_events,
            "authorization_key_available": (
                _review_authorization_key(required=False) is not None),
            "head_sha256": prev,
            "latest": latest_with_proof}


def append_method_spec_review(path: str | Path, spec: Mapping[str, Any], *,
                              reviewer: str, decision: str,
                              note: str = "",
                              interactive_authorization:
                              InteractiveReviewAuthorization | None = None) -> dict:
    if decision not in REVIEW_STATUSES[1:]:
        raise ValueError("method-spec review decision is invalid")
    if not str(reviewer or "").strip():
        raise ValueError("reviewer is required")
    auth = _verify_interactive_authorization(
        interactive_authorization, spec,
        reviewer=str(reviewer).strip(), decision=decision)
    ledger = Path(path)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(ledger, timeout=10.0) as locked:
        if not locked:
            raise TimeoutError("method-spec review ledger lock unavailable")
        if interactive_authorization.token in _USED_AUTHORIZATION_TOKENS:
            raise ValueError("interactive review authorization already consumed")
        state = read_method_spec_reviews(ledger)
        event = {
            "schema": REVIEW_SCHEMA,
            "seq": state["events"] + 1,
            "timestamp_ns": time.time_ns(),
            "paper_id": str(spec.get("paper_id") or ""),
            "method_spec_review_key": method_spec_review_key(spec),
            "pdf_sha256": str(spec.get("pdf_sha256") or ""),
            "spec_sha256": str(spec.get("spec_sha256") or ""),
            "reviewer": str(reviewer).strip(),
            "decision": decision,
            "note": str(note),
            "authorization": auth["authorization"],
            "authorization_version": auth["authorization_version"],
            "challenge_sha256": auth["challenge_sha256"],
            "nonce_sha256": auth["nonce_sha256"],
            "issued_at_ns": auth["issued_at_ns"],
            "challenge_binding_sha256": _authorization_binding(auth),
            "authorization_signature": interactive_authorization.token,
            "prev_sha256": state["head_sha256"],
        }
        event["event_sha256"] = _event_hash(event)
        blob = _canonical(event) + b"\n"
        fd = os.open(ledger, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            _USED_AUTHORIZATION_TOKENS.add(interactive_authorization.token)
            done = 0
            while done < len(blob):
                n = os.write(fd, blob[done:])
                if n <= 0:
                    raise OSError("method-spec review append made no progress")
                done += n
            os.fsync(fd)
        except Exception:
            _USED_AUTHORIZATION_TOKENS.discard(interactive_authorization.token)
            raise
        finally:
            os.close(fd)
        return {**event, "_ledger_head_sha256": event["event_sha256"]}


def _sentences(text: str):
    """Yield readable exact page slices without inventing sentence content."""
    for match in re.finditer(r"[^\n。！？.!?]{15,700}[。！？.!?]?", text):
        raw = match.group(0)
        left = len(raw) - len(raw.lstrip())
        quote = raw.strip()
        if quote:
            start = match.start() + left
            yield quote, start, start + len(quote)


def _loc(page_number: int, text: str, start: int, end: int,
         section: str = "AUTO_EXTRACTED") -> dict:
    quote = text[start:end]
    digest = hashlib.sha256(
        f"{page_number}:{start}:{end}:{quote}".encode("utf-8")).hexdigest()[:16]
    return {
        "location_id": f"loc_{digest}",
        "page_number": page_number,
        "section": section,
        "quote": quote,
        "quote_offsets": [start, end],
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def _first_sentence(pages: list[dict], patterns: tuple[str, ...]) -> tuple[str, dict] | None:
    rx = re.compile("|".join(f"(?:{p})" for p in patterns), re.I)
    for page in pages:
        text = str(page.get("text") or "")
        for quote, start, end in _sentences(text):
            if rx.search(quote):
                return quote[:700], _loc(int(page["page_number"]), text, start, end)
    return None


def _keyword_items(pages: list[dict], vocabulary: Mapping[str, str], *,
                   limit: int = 12) -> list[tuple[str, dict]]:
    found: list[tuple[str, dict]] = []
    seen: set[str] = set()
    for page in pages:
        text = str(page.get("text") or "")
        for quote, start, end in _sentences(text):
            for pattern, normalized in vocabulary.items():
                if normalized not in seen and re.search(pattern, quote, re.I):
                    found.append((normalized, _loc(
                        int(page["page_number"]), text, start, end)))
                    seen.add(normalized)
                    if len(found) >= limit:
                        return found
    return found


def build_paper_method_spec(page_store: Mapping[str, Any], *,
                            title: str = "", paper_id: str = "") -> dict:
    """Build a conservative PENDING specification from a verified page store."""
    pages = list(page_store.get("pages") or [])
    pdf_sha = str(page_store.get("pdf_sha256") or "")
    if not _is_sha256(pdf_sha) or not pages:
        raise ValueError("verified PDF page store is required")
    authoritative_paper_id = f"pdf:{pdf_sha}"
    paper_id = str(paper_id or authoritative_paper_id)
    if paper_id != authoritative_paper_id:
        raise ValueError("paper_id must equal pdf:<full-pdf-sha256>")
    values: dict[str, Any] = {field: NOT_STATED for field in SCALAR_FIELDS}
    values.update({field: [] for field in LIST_FIELDS})
    locations: dict[str, dict] = {}
    provenance: dict[str, list[dict]] = {field: [] for field in METHOD_FIELDS}

    scalar_patterns: dict[str, tuple[str, ...]] = {
        "research_question": (r"\bwe (study|investigate|examine|analy[sz]e|test|ask|propose)\b", r"本文(研究|考察|分析|提出|检验)"),
        "asset_class": (r"\b(stocks?|equity|equities|futures?|options?|bonds?|cryptocurrenc|foreign exchange|forex)\b", r"(股票|权益|期货|期权|债券|外汇|加密资产)"),
        "universe": (r"\b(universe|constituents?|S&P\s*500|Russell\s*\d+|CSI\s*\d+|A-?shares?)\b", r"(股票池|样本股|成分股|沪深300|中证500|中证A500|A股)"),
        "sample_period": (r"\b(sample|period|from)\b.{0,80}\b(19|20)\d{2}\b", r"(样本期|研究期间|从).{0,80}(19|20)\d{2}"),
        "prediction_target": (r"\b(predict|forecast|target|future|subsequent)\b.{0,80}\b(return|volatility|risk|price|drawdown)\b", r"(预测|目标|未来|后续).{0,80}(收益|波动|风险|价格|回撤)"),
        "horizon": (r"\b(next|subsequent|holding|forecast).{0,30}\b\d+\s*[- ]?(day|week|month|year)", r"(未来|后续|持有|预测).{0,30}\d+\s*(日|周|月|年)"),
        "model": (r"\b(model|regression|neural network|transformer|random forest|gradient boost|catboost|xgboost|lstm)\b", r"(模型|回归|神经网络|随机森林|梯度提升|深度学习)"),
        "loss_function": (r"\b(loss|objective function|mean squared error|cross[- ]entropy|Sharpe loss)\b", r"(损失函数|目标函数|均方误差|交叉熵|夏普损失)"),
        "training_scheme": (r"\b(train|validation|test set|out[- ]of[- ]sample|walk[- ]forward|cross[- ]validation)\b", r"(训练集|验证集|测试集|样本外|滚动训练|交叉验证)"),
        "portfolio_construction": (r"\b(long[- ]short|portfolio|top decile|bottom decile|equal[- ]weight|value[- ]weight|rebalance)\b", r"(多空|组合构建|等权|市值加权|调仓|分组组合)"),
        "cost_assumptions": (r"\b(transaction costs?|commission|slippage|bid[- ]ask|basis points?|bps)\b", r"(交易成本|手续费|滑点|买卖价差|基点)"),
    }
    for field, patterns in scalar_patterns.items():
        hit = _first_sentence(pages, patterns)
        if hit:
            value, location = hit
            values[field] = value
            locations[location["location_id"]] = location
            provenance[field].append({
                "value_index": None,
                "location_ids": [location["location_id"]],
                "inference_type": "EXACT_SOURCE_SENTENCE",
            })

    vocabularies = {
        "features": {
            r"\bmomentum\b|动量": "momentum", r"\bvolatility\b|波动率": "volatility",
            r"\bvolume\b|成交量": "volume", r"\bMACD\b": "MACD",
            r"\bsentiment\b|情绪": "sentiment", r"\bvalue\b|价值因子": "value",
            r"\bliquidity\b|流动性": "liquidity", r"\bsize\b|规模因子": "size",
        },
        "evaluation_metrics": {
            r"\bRank\s*IC\b": "RankIC", r"\bICIR\b": "ICIR",
            r"\bSharpe\b|夏普": "Sharpe", r"\bAUC\b": "AUC",
            r"\bR\s*\^?2\b|决定系数": "R2", r"\bmaximum drawdown\b|最大回撤": "maximum_drawdown",
            r"\bturnover\b|换手": "turnover", r"\baccuracy\b|准确率": "accuracy",
        },
    }
    for field, vocabulary in vocabularies.items():
        for idx, (value, location) in enumerate(_keyword_items(pages, vocabulary)):
            values[field].append(value)
            locations[location["location_id"]] = location
            provenance[field].append({
                "value_index": idx,
                "location_ids": [location["location_id"]],
                "inference_type": "NORMALIZED_EXACT_KEYWORD",
            })

    failure_hit = _first_sentence(pages, (
        r"\b(limitations?|fails?|failure|underperform|does not|cannot|breakdown)\b",
        r"(局限|失败|失效|不适用|表现较差|无法|不能)",
    ))
    if failure_hit:
        value, location = failure_hit
        values["failure_conditions"] = [value]
        locations[location["location_id"]] = location
        provenance["failure_conditions"] = [{
            "value_index": 0, "location_ids": [location["location_id"]],
            "inference_type": "EXACT_SOURCE_SENTENCE",
        }]

    # Formula extraction is intentionally narrow: only lines explicitly
    # introduced as an equation/formula and containing an equality sign.
    formula_rx = re.compile(r"(?:equation|formula|Eq\.?|公式|方程).{0,80}=.{1,180}", re.I)
    for page in pages:
        text = str(page.get("text") or "")
        for match in formula_rx.finditer(text):
            value = match.group(0).strip()[:260]
            start = match.start() + (len(match.group(0)) - len(match.group(0).lstrip()))
            end = start + len(value)
            location = _loc(int(page["page_number"]), text, start, end)
            idx = len(values["formulas"])
            values["formulas"].append(value)
            locations[location["location_id"]] = location
            provenance["formulas"].append({
                "value_index": idx, "location_ids": [location["location_id"]],
                "inference_type": "EXACT_FORMULA_TEXT",
            })
            if idx >= 7:
                break
        if len(values["formulas"]) >= 8:
            break

    filled = sum(values[f] != NOT_STATED for f in SCALAR_FIELDS)
    filled += sum(bool(values[f]) for f in LIST_FIELDS)
    status = "EMPTY" if filled == 0 else ("COMPLETE" if filled == len(METHOD_FIELDS) else "PARTIAL")
    spec = {
        "schema": SCHEMA,
        "paper_id": paper_id,
        "paper_title": str(title).strip() or NOT_STATED,
        "pdf_sha256": pdf_sha,
        **values,
        "source_locations": list(locations.values()),
        "field_provenance": provenance,
        "extraction_status": status,
        "human_review_status": "PENDING",
        "extractor": "deterministic_conservative_v1",
    }
    spec["spec_sha256"] = method_spec_sha256(spec)
    return spec


def validate_paper_method_spec(spec: Mapping[str, Any], *,
                               page_store: Mapping[str, Any] | str | Path,
                               human_reviews: Mapping[str, Any] | None = None,
                               require_human_approval: bool = False) -> dict:
    errors: list[str] = []
    if spec.get("schema") != SCHEMA:
        errors.append("schema_invalid")
    if not str(spec.get("paper_id") or "").strip():
        errors.append("paper_id_required")
    if not isinstance(spec.get("paper_title"), str) or not spec.get("paper_title").strip():
        errors.append("paper_title_required")
    if not _is_sha256(spec.get("pdf_sha256")):
        errors.append("pdf_sha256_invalid")
    elif spec.get("paper_id") != f"pdf:{spec.get('pdf_sha256')}":
        errors.append("paper_id_pdf_sha256_mismatch")
    for field in SCALAR_FIELDS:
        if not isinstance(spec.get(field), str) or not str(spec.get(field)).strip():
            errors.append(f"{field}_must_be_string_or_NOT_STATED")
    for field in LIST_FIELDS:
        value = spec.get(field)
        if (not isinstance(value, list)
                or any(not isinstance(x, str) or not x.strip() for x in value)):
            errors.append(f"{field}_must_be_nonempty_string_list")
    if spec.get("extraction_status") not in EXTRACTION_STATUSES:
        errors.append("extraction_status_invalid")
    else:
        filled = sum(spec.get(field) != NOT_STATED for field in SCALAR_FIELDS)
        filled += sum(bool(spec.get(field)) for field in LIST_FIELDS)
        expected_status = (
            "EMPTY" if filled == 0
            else ("COMPLETE" if filled == len(METHOD_FIELDS) else "PARTIAL"))
        if spec.get("extraction_status") != expected_status:
            errors.append("extraction_status_content_mismatch")
    if spec.get("human_review_status") not in REVIEW_STATUSES:
        errors.append("human_review_status_invalid")
    if spec.get("spec_sha256") != method_spec_sha256(spec):
        errors.append("spec_sha256_mismatch")
    try:
        store = (read_pdf_page_store(page_store)
                 if isinstance(page_store, (str, Path)) else dict(page_store))
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        store = {}
        errors.append(f"page_store_invalid:{type(exc).__name__}")
    if store and store.get("pdf_sha256") != spec.get("pdf_sha256"):
        errors.append("pdf_sha256_mismatch")

    locations = spec.get("source_locations")
    if not isinstance(locations, list):
        locations = []
        errors.append("source_locations_required")
    by_id: dict[str, Mapping[str, Any]] = {}
    for idx, loc in enumerate(locations):
        if not isinstance(loc, Mapping):
            errors.append(f"source_locations[{idx}]_not_object")
            continue
        lid = str(loc.get("location_id") or "")
        if not lid or lid in by_id:
            errors.append(f"source_locations[{idx}]_id_invalid")
            continue
        by_id[lid] = loc
        if (not isinstance(loc.get("section"), str)
                or not str(loc.get("section") or "").strip()):
            errors.append(f"source_locations[{idx}]_section_required")
        try:
            page_no = int(loc.get("page_number"))
            start, end = loc.get("quote_offsets")
            text = str(store["pages"][page_no - 1]["text"])
            if (page_no <= 0 or start < 0 or end <= start or end > len(text)
                    or text[start:end] != str(loc.get("quote") or "")
                    or hashlib.sha256(text.encode("utf-8")).hexdigest()
                    != loc.get("text_sha256")):
                errors.append(f"source_locations[{idx}]_not_exact_page_slice")
        except (IndexError, KeyError, TypeError, ValueError):
            errors.append(f"source_locations[{idx}]_invalid")

    provenance = spec.get("field_provenance")
    if not isinstance(provenance, Mapping):
        provenance = {}
        errors.append("field_provenance_required")
    for field in METHOD_FIELDS:
        rows = provenance.get(field)
        if not isinstance(rows, list):
            errors.append(f"field_provenance.{field}_required")
            continue
        value = spec.get(field)
        expected = ([] if value == NOT_STATED else [None]) if field in SCALAR_FIELDS else list(range(len(value or [])))
        actual = []
        for idx, row in enumerate(rows):
            if not isinstance(row, Mapping):
                errors.append(f"field_provenance.{field}[{idx}]_invalid")
                continue
            actual.append(row.get("value_index"))
            if row.get("inference_type") not in INFERENCE_TYPES:
                errors.append(
                    f"field_provenance.{field}[{idx}]_inference_type_invalid")
            ids = row.get("location_ids")
            if not isinstance(ids, list) or not ids or any(str(x) not in by_id for x in ids):
                errors.append(f"field_provenance.{field}[{idx}]_location_invalid")
        if actual != expected:
            errors.append(f"field_provenance.{field}_coverage_mismatch")

    review_state = human_reviews or {}
    if isinstance(review_state.get("latest"), Mapping):
        review_map = review_state["latest"]
        ledger_head = str(review_state.get("head_sha256") or "")
    else:
        review_map = review_state
        ledger_head = ""
    review = review_map.get(method_spec_review_key(spec))
    effective_review = str(spec.get("human_review_status") or "")
    trusted_review = bool(
        isinstance(review, Mapping)
        and _review_event_authorization_trusted(review, spec))
    if trusted_review:
        effective_review = str(review.get("decision") or effective_review)
    approved = bool(trusted_review
                    and review.get("decision") == "HUMAN_APPROVED")
    if isinstance(review, Mapping) and not trusted_review:
        errors.append("human_review_event_untrusted")
    # A JSON field cannot self-assert approval; only a matching hash-chain
    # event is trusted. The spec file remains immutable after review.
    if spec.get("human_review_status") == "HUMAN_APPROVED" and not approved:
        errors.append("human_review_approval_untrusted")
    if require_human_approval and not approved:
        errors.append("method_spec_not_human_approved")
    event_sha = str(review.get("event_sha256") or "") if trusted_review else ""
    if not ledger_head and isinstance(review, Mapping):
        ledger_head = str(review.get("_ledger_head_sha256") or "")
    proof = {
        "method_spec_review_key": method_spec_review_key(spec),
        "review_event_sha256": event_sha,
        "review_ledger_head_sha256": (
            ledger_head if _is_sha256(ledger_head) else ""),
    }
    proof["review_proof_sha256"] = hashlib.sha256(
        _canonical(proof)).hexdigest()
    return {
        "ok": not errors,
        "paper_id": str(spec.get("paper_id") or ""),
        "extraction_status": str(spec.get("extraction_status") or ""),
        "human_review_status": effective_review,
        "human_review_event_trusted": trusted_review,
        "human_approval_trusted": approved,
        **proof,
        "errors": errors,
    }


def write_paper_method_spec(page_store_path: str | Path, out_path: str | Path,
                            *, title: str = "", paper_id: str = "") -> dict:
    store = read_pdf_page_store(page_store_path)
    spec = build_paper_method_spec(store, title=title, paper_id=paper_id)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(_canonical(spec) + b"\n")
    return spec


def read_paper_method_spec(path: str | Path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
        raise ValueError("unsupported paper method-spec schema")
    return payload


__all__ = [
    "SCHEMA", "NOT_STATED", "SCALAR_FIELDS", "LIST_FIELDS", "METHOD_FIELDS",
    "EXTRACTION_STATUSES", "INFERENCE_TYPES", "build_paper_method_spec",
    "write_paper_method_spec", "read_paper_method_spec",
    "validate_paper_method_spec", "method_spec_sha256",
    "method_spec_review_key", "read_method_spec_reviews",
    "append_method_spec_review", "method_spec_review_challenge",
    "request_interactive_method_spec_review_authorization",
    "InteractiveReviewAuthorization", "INTERACTIVE_AUTHORIZATION",
    "REVIEW_AUTH_KEY_ENV",
]
