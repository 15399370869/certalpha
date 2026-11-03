"""Three-layer paper fact, inference and engineering-adaptation provenance.

The model is intentionally stricter than a citation list.  A paper-backed
claim must resolve to exact bytes extracted from a hash-pinned PDF page, while
AI and engineering choices must explicitly say that they are not quotations.
Expression provenance is checked against a deterministic AST inventory so a
window, operator or field cannot disappear behind one vague citation.
"""
from __future__ import annotations

import ast
import hashlib
import hmac
import json
import os
import secrets
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, TextIO

from .task_control import file_lock

CLAIM_TYPES = (
    "PAPER_EXPLICIT", "PAPER_DERIVED", "LITERATURE_SYNTHESIS",
    "SYSTEM_ADAPTATION", "AI_HYPOTHESIS", "UNSUPPORTED",
)
CLAIM_ROLES = (
    "ECONOMIC_MECHANISM", "METHOD_SPECIFICATION", "EMPIRICAL_RESULT",
    "DATA_SCOPE", "FAILURE_CONDITION", "OTHER",
)
PAPER_TYPES = frozenset({"PAPER_EXPLICIT", "PAPER_DERIVED"})
ENTAILMENT_LABELS = (
    "ENTAILED", "PARTIALLY_ENTAILED", "CONTRADICTED", "UNSUPPORTED",
    "TASK_DRIFT", "NOT_CHECKED", "NOT_APPLICABLE",
)
HUMAN_REVIEW_STATUSES = (
    "PENDING", "HUMAN_APPROVED", "HUMAN_REJECTED", "NEEDS_REVISION",
)
CLAIM_REQUIRED = (
    "claim_id", "claim_text", "claim_type", "claim_role", "paper_id", "pdf_sha256",
    "page_number", "section", "quote", "quote_offsets", "retrieval_score",
    "entailment_label", "human_review_status",
)
ATTRIBUTION_REQUIRED = (
    "node_key", "node_text", "claim_type", "claim_ids", "rationale",
    "requires_revalidation",
)

CLAIM_REVIEW_SCHEMA = "certalpha-claim-human-review-v2"
CLAIM_REVIEW_AUTHORIZATION = "INTERACTIVE_HUMAN"
CLAIM_REVIEW_AUTH_VERSION = "TTY_CHALLENGE_HMAC_V1"
CLAIM_REVIEW_AUTH_KEY_ENV = "CERTALPHA_CLAIM_REVIEW_KEY"
_CLAIM_AUTHORIZATION_MAX_AGE_NS = 15 * 60 * 1_000_000_000
_USED_CLAIM_AUTHORIZATION_TOKENS: set[str] = set()


@dataclass(frozen=True)
class InteractiveClaimReviewAuthorization:
    """Short-lived proof of a real TTY challenge, bound to one claim decision."""

    payload: Mapping[str, Any]
    token: str


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_sha256(value: Any) -> bool:
    text = str(value or "").lower()
    return len(text) == 64 and all(ch in "0123456789abcdef" for ch in text)


def _empty_source_fields(claim: Mapping[str, Any]) -> bool:
    return (not str(claim.get("paper_id") or "").strip()
            and not str(claim.get("pdf_sha256") or "").strip()
            and claim.get("page_number") in (None, "")
            and not str(claim.get("section") or "").strip()
            and not str(claim.get("quote") or "").strip()
            and claim.get("quote_offsets") in (None, [], ""))


def claim_review_key(claim: Mapping[str, Any]) -> str:
    bound = {key: claim.get(key) for key in (
        "claim_id", "claim_text", "claim_type", "claim_role", "paper_id", "pdf_sha256",
        "page_number", "section", "quote", "quote_offsets",
        "entailment_label", "financial_nli",
    )}
    return hashlib.sha256(json.dumps(
        bound, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode("utf-8")).hexdigest()


def claim_review_challenge(claim: Mapping[str, Any], *, reviewer: str,
                           decision: str, nonce: str) -> str:
    """Return the exact phrase required for one claim-bound human review."""
    if decision not in HUMAN_REVIEW_STATUSES[1:]:
        raise ValueError("review decision is invalid")
    reviewer = str(reviewer or "").strip()
    nonce = str(nonce or "").strip()
    if not reviewer:
        raise ValueError("reviewer is required")
    if not nonce:
        raise ValueError("review challenge nonce is required")
    return (
        f"CONFIRM {decision} {claim_review_key(claim)[:16]} "
        f"{str(claim.get('pdf_sha256') or 'NO_PDF')[:16]} "
        f"p{claim.get('page_number')} {nonce}"
    )


def _claim_auth_canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _claim_review_authorization_key(*, required: bool) -> bytes | None:
    value = os.environ.get(CLAIM_REVIEW_AUTH_KEY_ENV, "")
    if len(value.encode("utf-8")) < 32:
        if required:
            raise RuntimeError(
                f"{CLAIM_REVIEW_AUTH_KEY_ENV} must be set to an external "
                "secret containing at least 32 UTF-8 bytes")
        return None
    return value.encode("utf-8")


def _claim_authorization_token(payload: Mapping[str, Any]) -> str:
    key = _claim_review_authorization_key(required=True)
    assert key is not None
    return hmac.new(key, _claim_auth_canonical(payload),
                    hashlib.sha256).hexdigest()


def _claim_authorization_binding(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_claim_auth_canonical(payload)).hexdigest()


def request_interactive_claim_review_authorization(
        claim: Mapping[str, Any], *, reviewer: str, decision: str,
        input_stream: TextIO | None = None,
        output_stream: TextIO | None = None
) -> InteractiveClaimReviewAuthorization:
    """Mint a short-lived authorization only after an exact real-TTY challenge."""
    input_stream = input_stream or sys.stdin
    output_stream = output_stream or sys.stdout
    if not (callable(getattr(input_stream, "isatty", None))
            and input_stream.isatty()
            and callable(getattr(output_stream, "isatty", None))
            and output_stream.isatty()):
        raise RuntimeError(
            "interactive TTY is required for a trusted claim review")
    _claim_review_authorization_key(required=True)
    nonce = secrets.token_hex(6)
    phrase = claim_review_challenge(
        claim, reviewer=reviewer, decision=decision, nonce=nonce)
    output_stream.write(
        "\nTrusted review requires an exact, claim-bound confirmation.\n"
        "Retype the following line exactly (Ctrl+C to abort):\n"
        f"{phrase}\n> ")
    output_stream.flush()
    entered = input_stream.readline()
    if entered == "":
        raise RuntimeError("interactive review input closed before confirmation")
    if entered.rstrip("\r\n") != phrase:
        raise ValueError("interactive review challenge did not match")
    payload = {
        "authorization": CLAIM_REVIEW_AUTHORIZATION,
        "authorization_version": CLAIM_REVIEW_AUTH_VERSION,
        "claim_id": str(claim.get("claim_id") or ""),
        "claim_review_key": claim_review_key(claim),
        "pdf_sha256": str(claim.get("pdf_sha256") or ""),
        "reviewer": str(reviewer or "").strip(),
        "decision": decision,
        "challenge_sha256": hashlib.sha256(
            phrase.encode("utf-8")).hexdigest(),
        "nonce_sha256": hashlib.sha256(nonce.encode("utf-8")).hexdigest(),
        "issued_at_ns": time.time_ns(),
    }
    return InteractiveClaimReviewAuthorization(
        payload=payload, token=_claim_authorization_token(payload))


def _verify_claim_interactive_authorization(
        authorization: InteractiveClaimReviewAuthorization | None,
        claim: Mapping[str, Any], *, reviewer: str, decision: str) -> dict:
    if not isinstance(authorization, InteractiveClaimReviewAuthorization):
        raise ValueError("trusted claim review requires interactive TTY authorization")
    payload = dict(authorization.payload)
    if not hmac.compare_digest(
            str(authorization.token), _claim_authorization_token(payload)):
        raise ValueError("claim review authorization signature invalid")
    if authorization.token in _USED_CLAIM_AUTHORIZATION_TOKENS:
        raise ValueError("claim review authorization already consumed")
    expected = {
        "authorization": CLAIM_REVIEW_AUTHORIZATION,
        "authorization_version": CLAIM_REVIEW_AUTH_VERSION,
        "claim_id": str(claim.get("claim_id") or ""),
        "claim_review_key": claim_review_key(claim),
        "pdf_sha256": str(claim.get("pdf_sha256") or ""),
        "reviewer": str(reviewer or "").strip(),
        "decision": decision,
    }
    if any(payload.get(key) != value for key, value in expected.items()):
        raise ValueError("claim review authorization is not bound to this decision")
    issued = payload.get("issued_at_ns")
    now = time.time_ns()
    if (not isinstance(issued, int) or issued > now
            or now - issued > _CLAIM_AUTHORIZATION_MAX_AGE_NS):
        raise ValueError("claim review authorization expired")
    for field in ("challenge_sha256", "nonce_sha256"):
        if not _is_sha256(payload.get(field)):
            raise ValueError(f"claim review authorization {field} invalid")
    return payload


def _stored_claim_authorization_signature_valid(
        event: Mapping[str, Any]) -> bool:
    key = _claim_review_authorization_key(required=False)
    signature = str(event.get("authorization_signature") or "")
    if key is None or not _is_sha256(signature):
        return False
    fields = (
        "authorization", "authorization_version", "claim_id",
        "claim_review_key", "pdf_sha256", "reviewer", "decision",
        "challenge_sha256", "nonce_sha256", "issued_at_ns",
    )
    payload = {field: event.get(field) for field in fields}
    expected = hmac.new(key, _claim_auth_canonical(payload),
                        hashlib.sha256).hexdigest()
    return hmac.compare_digest(signature, expected)


def _claim_review_event_authorization_trusted(
        event: Mapping[str, Any], claim: Mapping[str, Any]) -> bool:
    if (event.get("schema") != CLAIM_REVIEW_SCHEMA
            or event.get("authorization") != CLAIM_REVIEW_AUTHORIZATION
            or event.get("authorization_version") != CLAIM_REVIEW_AUTH_VERSION
            or event.get("claim_id") != str(claim.get("claim_id") or "")
            or event.get("claim_review_key") != claim_review_key(claim)
            or event.get("pdf_sha256") != str(claim.get("pdf_sha256") or "")):
        return False
    fields = (
        "authorization", "authorization_version", "claim_id",
        "claim_review_key", "pdf_sha256", "reviewer", "decision",
        "challenge_sha256", "nonce_sha256", "issued_at_ns",
    )
    payload = {field: event.get(field) for field in fields}
    issued = event.get("issued_at_ns")
    recorded = event.get("timestamp_ns")
    return bool(
        isinstance(issued, int) and isinstance(recorded, int)
        and issued <= recorded <= issued + _CLAIM_AUTHORIZATION_MAX_AGE_NS
        and _is_sha256(event.get("challenge_sha256"))
        and _is_sha256(event.get("nonce_sha256"))
        and _is_sha256(event.get("challenge_binding_sha256"))
        and hmac.compare_digest(
            str(event.get("challenge_binding_sha256")),
            _claim_authorization_binding(payload))
        and _stored_claim_authorization_signature_valid(event)
        and event.get("event_sha256") == _review_event_hash(event)
    )


def _review_event_hash(event: Mapping[str, Any]) -> str:
    payload = {k: v for k, v in event.items()
               if k != "event_sha256" and not str(k).startswith("_")}
    return hashlib.sha256(json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode("utf-8")).hexdigest()


def read_claim_reviews(path: str | Path) -> dict:
    ledger = Path(path)
    rows = []
    if ledger.is_file():
        rows = [json.loads(line) for line in ledger.read_text(
            encoding="utf-8").splitlines() if line.strip()]
    prev = "0" * 64
    latest: dict[str, dict] = {}
    trusted_events = 0
    untrusted_interactive_events = 0
    authorization_signatures: set[str] = set()
    for seq, row in enumerate(rows, 1):
        if not isinstance(row, Mapping):
            raise ValueError("claim review ledger row is not an object")
        if (row.get("schema") not in (
                "certalpha-claim-human-review-v1", CLAIM_REVIEW_SCHEMA)
                or row.get("seq") != seq or row.get("prev_sha256") != prev
                or row.get("event_sha256") != _review_event_hash(row)):
            raise ValueError("claim review ledger hash chain invalid")
        prev = row["event_sha256"]
        latest[str(row.get("claim_review_key") or "")] = row
        if row.get("authorization") == CLAIM_REVIEW_AUTHORIZATION:
            signature = str(row.get("authorization_signature") or "")
            if signature and signature in authorization_signatures:
                raise ValueError("claim review authorization token replayed")
            if signature:
                authorization_signatures.add(signature)
            if _stored_claim_authorization_signature_valid(row):
                trusted_events += 1
            else:
                untrusted_interactive_events += 1
    latest_with_proof = {
        key: {**row, "_ledger_head_sha256": prev}
        for key, row in latest.items()
    }
    return {
        "valid": True,
        "events": len(rows),
        "trusted_events": trusted_events,
        "untrusted_interactive_events": untrusted_interactive_events,
        "authorization_key_available": (
            _claim_review_authorization_key(required=False) is not None),
        "authorization_signatures": sorted(authorization_signatures),
        "head_sha256": prev,
        "latest": latest_with_proof,
    }


def append_claim_review(path: str | Path, claim: Mapping[str, Any], *,
                        reviewer: str, decision: str, note: str = "",
                        interactive_authorization:
                        InteractiveClaimReviewAuthorization | None = None,
                        interactive_human: bool | None = None) -> dict:
    if decision not in ("HUMAN_APPROVED", "HUMAN_REJECTED", "NEEDS_REVISION"):
        raise ValueError("review decision is invalid")
    if not str(reviewer or "").strip():
        raise ValueError("reviewer is required")
    if interactive_human is not None:
        raise ValueError(
            "interactive_human is not a security proof; request a signed "
            "interactive authorization")
    auth = _verify_claim_interactive_authorization(
        interactive_authorization, claim,
        reviewer=str(reviewer).strip(), decision=decision)
    ledger = Path(path)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(ledger, timeout=10.0) as locked:
        if not locked:
            raise TimeoutError("claim review ledger lock unavailable")
        state = read_claim_reviews(ledger)
        if interactive_authorization.token in set(
                state.get("authorization_signatures") or []):
            raise ValueError("claim review authorization already consumed")
        event = {
            "schema": CLAIM_REVIEW_SCHEMA,
            "seq": state["events"] + 1,
            "timestamp_ns": time.time_ns(),
            "claim_id": str(claim.get("claim_id") or ""),
            "claim_review_key": claim_review_key(claim),
            "pdf_sha256": str(claim.get("pdf_sha256") or ""),
            "reviewer": str(reviewer).strip(),
            "decision": decision,
            "note": str(note),
            "authorization": auth["authorization"],
            "authorization_version": auth["authorization_version"],
            "challenge_sha256": auth["challenge_sha256"],
            "nonce_sha256": auth["nonce_sha256"],
            "issued_at_ns": auth["issued_at_ns"],
            "challenge_binding_sha256": _claim_authorization_binding(auth),
            "authorization_signature": interactive_authorization.token,
            "prev_sha256": state["head_sha256"],
        }
        event["event_sha256"] = _review_event_hash(event)
        blob = (json.dumps(event, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":")) + "\n").encode("utf-8")
        fd = os.open(ledger, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            _USED_CLAIM_AUTHORIZATION_TOKENS.add(
                interactive_authorization.token)
            view = memoryview(blob)
            written = 0
            while written < len(view):
                count = os.write(fd, view[written:])
                if count <= 0:
                    raise OSError("claim review ledger append made no progress")
                written += count
            os.fsync(fd)
        except Exception:
            _USED_CLAIM_AUTHORIZATION_TOKENS.discard(
                interactive_authorization.token)
            raise
        finally:
            os.close(fd)
        return {**event, "_ledger_head_sha256": event["event_sha256"]}


def write_pdf_page_store(pdf_path: str | Path, out_path: str | Path) -> dict:
    """Extract page text and bind it to the real PDF byte hash."""
    pdf = Path(pdf_path)
    raw = pdf.read_bytes()
    if not raw.startswith(b"%PDF-"):
        raise ValueError("not a valid PDF byte stream")
    try:
        import pymupdf
    except ImportError as exc:  # fail closed: no fake page numbering
        raise RuntimeError("pymupdf is required for page-level provenance") from exc
    doc = pymupdf.open(str(pdf))
    try:
        pages = []
        for idx, page in enumerate(doc, 1):
            text = page.get_text() or ""
            pages.append({
                "page_number": idx,
                "text": text,
                "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            })
    finally:
        doc.close()
    payload = {
        "schema": "certalpha-pdf-page-store-v1",
        "pdf_name": pdf.name,
        "pdf_sha256": _sha256_bytes(raw),
        "page_count": len(pages),
        "pages": pages,
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False) + "\n"
    out.write_text(blob, encoding="utf-8")
    return payload


def read_pdf_page_store(path: str | Path) -> dict:
    store_path = Path(path)
    payload = json.loads(store_path.read_text(encoding="utf-8"))
    if payload.get("schema") != "certalpha-pdf-page-store-v1":
        raise ValueError("unsupported PDF page store schema")
    pages = payload.get("pages")
    if not _is_sha256(payload.get("pdf_sha256")) or not isinstance(pages, list):
        raise ValueError("invalid PDF page store")
    for expected, page in enumerate(pages, 1):
        text = str((page or {}).get("text") or "")
        if page.get("page_number") != expected:
            raise ValueError("non-contiguous page numbering")
        if page.get("text_sha256") != hashlib.sha256(text.encode("utf-8")).hexdigest():
            raise ValueError(f"page {expected} text hash mismatch")
    if payload.get("page_count") != len(pages):
        raise ValueError("page count mismatch")
    pdf_path = store_path.parent / str(payload.get("pdf_name") or "")
    if not pdf_path.is_file() or _sha256_bytes(pdf_path.read_bytes()) != payload["pdf_sha256"]:
        raise ValueError("PDF bytes missing or hash mismatch")
    # The sidecar is a cache, not an authority.  Re-extract the hash-pinned PDF
    # so a forged sidecar with self-consistent page hashes cannot invent quotes.
    try:
        import pymupdf
    except ImportError as exc:
        raise RuntimeError("pymupdf is required for page-store verification") from exc
    try:
        doc = pymupdf.open(str(pdf_path))
        extracted = [page.get_text() or "" for page in doc]
    except Exception as exc:  # noqa: BLE001 - fail closed on parser errors
        raise ValueError(f"PDF text re-extraction failed: {type(exc).__name__}") from None
    finally:
        if "doc" in locals():
            doc.close()
    if len(extracted) != len(pages):
        raise ValueError("PDF re-extracted page count mismatch")
    for expected, (actual, cached) in enumerate(zip(extracted, pages), 1):
        if actual != str(cached.get("text") or ""):
            raise ValueError(f"PDF re-extracted page {expected} text mismatch")
    return payload


def _page_store_for(paper_id: str, page_stores: Mapping[str, Any]) -> dict | None:
    raw = page_stores.get(paper_id)
    if raw is None:
        return None
    return read_pdf_page_store(raw) if isinstance(raw, (str, Path)) else dict(raw)


def validate_claim(claim: Mapping[str, Any], *,
                   page_stores: Mapping[str, Any] | None = None,
                   human_reviews: Mapping[str, Any] | None = None,
                   expression: str = "") -> dict:
    errors: list[str] = []
    missing = [key for key in CLAIM_REQUIRED if key not in claim]
    errors.extend(f"{key}_missing" for key in missing)
    ctype = str(claim.get("claim_type") or "")
    if ctype not in CLAIM_TYPES:
        errors.append("claim_type_invalid")
    claim_role = str(claim.get("claim_role") or "")
    if claim_role not in CLAIM_ROLES:
        errors.append("claim_role_invalid")
    if not str(claim.get("claim_id") or "").strip():
        errors.append("claim_id_empty")
    if not str(claim.get("claim_text") or "").strip():
        errors.append("claim_text_empty")
    try:
        score = float(claim.get("retrieval_score"))
        if not 0.0 <= score <= 1.0:
            errors.append("retrieval_score_out_of_range")
    except (TypeError, ValueError):
        errors.append("retrieval_score_invalid")
    entailment = str(claim.get("entailment_label") or "")
    if entailment not in ENTAILMENT_LABELS:
        errors.append("entailment_label_invalid")
    review = str(claim.get("human_review_status") or "")
    if review not in HUMAN_REVIEW_STATUSES:
        errors.append("human_review_status_invalid")

    quote_verified = False
    nli_report: dict[str, Any] = {}
    human_approval_trusted = False
    review_event_sha256 = ""
    review_ledger_head_sha256 = ""
    review_proof_sha256 = ""
    if ctype in PAPER_TYPES:
        paper_id = str(claim.get("paper_id") or "").strip()
        if not paper_id:
            errors.append("paper_id_required")
        if not _is_sha256(claim.get("pdf_sha256")):
            errors.append("pdf_sha256_required")
        if not isinstance(claim.get("page_number"), int) \
                or isinstance(claim.get("page_number"), bool) \
                or int(claim.get("page_number") or 0) <= 0:
            errors.append("page_number_required")
        if not str(claim.get("section") or "").strip():
            errors.append("section_required")
        quote = str(claim.get("quote") or "")
        offsets = claim.get("quote_offsets")
        if not quote.strip():
            errors.append("quote_required")
        if (not isinstance(offsets, list) or len(offsets) != 2
                or any(isinstance(x, bool) or not isinstance(x, int) for x in offsets)
                or (len(offsets) == 2 and offsets[1] <= offsets[0])):
            errors.append("quote_offsets_invalid")
        try:
            store = _page_store_for(paper_id, page_stores or {})
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            store = None
            errors.append(f"page_store_invalid:{type(exc).__name__}")
        if store is None:
            if not any(e.startswith("page_store_invalid:") for e in errors):
                errors.append("page_store_missing")
        elif not any(e in errors for e in (
                "page_number_required", "quote_required", "quote_offsets_invalid")):
            if store.get("pdf_sha256") != claim.get("pdf_sha256"):
                errors.append("pdf_sha256_mismatch")
            else:
                page_no = int(claim["page_number"])
                if page_no > len(store["pages"]):
                    errors.append("page_number_out_of_range")
                else:
                    text = str(store["pages"][page_no - 1].get("text") or "")
                    start, end = claim["quote_offsets"]
                    if start < 0 or end > len(text):
                        errors.append("quote_offsets_out_of_range")
                    elif text[start:end] != quote:
                        errors.append("quote_not_exact_page_slice")
                    else:
                        quote_verified = True
        finance_nli = claim.get("financial_nli")
        if not isinstance(finance_nli, Mapping):
            errors.append("financial_nli_required")
        else:
            from .finance_nli import adjudicate_financial_nli
            nli_expression = expression or str(
                (finance_nli.get("implementation_spec") or {}).get("expression") or "")
            nli_report = adjudicate_financial_nli(
                premise=quote, hypothesis=str(claim.get("claim_text") or ""),
                expression=nli_expression, evaluation=finance_nli)
            errors.extend(f"financial_nli.{error}"
                          for error in nli_report.get("errors", []))
            if entailment != nli_report.get("final_label"):
                errors.append("entailment_label_not_adjudicated_result")
        if not nli_report or nli_report.get("final_label") != "ENTAILED":
            errors.append("paper_claim_not_entailed")
        review_key = claim_review_key(claim)
        review_event = (human_reviews or {}).get(review_key)
        if review != "HUMAN_APPROVED":
            errors.append("paper_claim_not_human_approved")
        else:
            human_approval_trusted = bool(
                isinstance(review_event, Mapping)
                and review_event.get("decision") == "HUMAN_APPROVED"
                and _claim_review_event_authorization_trusted(
                    review_event, claim))
            if not human_approval_trusted:
                errors.append("human_review_approval_untrusted")
            else:
                review_event_sha256 = str(
                    review_event.get("event_sha256") or "")
                review_ledger_head_sha256 = str(
                    review_event.get("_ledger_head_sha256") or "")
                if (_is_sha256(review_event_sha256)
                        and _is_sha256(review_ledger_head_sha256)):
                    review_proof_sha256 = hashlib.sha256(
                        _claim_auth_canonical({
                            "claim_review_key": review_key,
                            "review_event_sha256": review_event_sha256,
                            "review_ledger_head_sha256":
                                review_ledger_head_sha256,
                            "decision": "HUMAN_APPROVED",
                            "authorization_version":
                                CLAIM_REVIEW_AUTH_VERSION,
                        })).hexdigest()
                else:
                    human_approval_trusted = False
                    errors.append("human_review_proof_incomplete")
    elif ctype == "LITERATURE_SYNTHESIS":
        if not _empty_source_fields(claim):
            errors.append("synthesis_must_not_fake_direct_quote")
        supporting = claim.get("supporting_claim_ids")
        if not isinstance(supporting, list) or len(set(map(str, supporting))) < 2:
            errors.append("synthesis_requires_two_supporting_claims")
    elif ctype in CLAIM_TYPES:
        if not _empty_source_fields(claim):
            errors.append("nonpaper_claim_must_have_empty_source_fields")
        if entailment not in ("NOT_APPLICABLE", "NOT_CHECKED"):
            errors.append("nonpaper_entailment_invalid")

    return {
        "ok": not errors,
        "claim_id": str(claim.get("claim_id") or ""),
        "claim_type": ctype,
        "claim_role": claim_role,
        "quote_verified": quote_verified,
        "human_review_status": review,
        "human_approval_trusted": human_approval_trusted,
        "claim_review_key": (
            claim_review_key(claim) if ctype in PAPER_TYPES else ""),
        "review_event_sha256": review_event_sha256,
        "review_ledger_head_sha256": review_ledger_head_sha256,
        "review_proof_sha256": review_proof_sha256,
        "financial_nli": nli_report,
        "errors": errors,
    }


def expression_node_inventory(expression: str) -> list[dict]:
    """Return stable, human-authorable keys for material expression nodes."""
    tree = ast.parse(expression, mode="eval")
    found: dict[str, dict] = {}

    def add(key: str, text: str, kind: str) -> None:
        found.setdefault(key, {"node_key": key, "node_text": text,
                               "node_kind": kind})

    arith = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul",
             ast.Div: "div", ast.Pow: "pow", ast.Mod: "mod"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            add(f"operator:{node.func.id}", node.func.id, "operator")
        elif isinstance(node, ast.Name):
            # Function names are represented by operator:* through ast.Call.
            if not any(isinstance(parent, ast.Call) and parent.func is node
                       for parent in ast.walk(tree)):
                add(f"field:{node.id}", node.id, "field")
        elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
                and not isinstance(node.value, bool):
            add(f"literal:{node.value}", str(node.value), "literal")
        elif isinstance(node, ast.BinOp) and type(node.op) in arith:
            name = arith[type(node.op)]
            add(f"arithmetic:{name}", name, "arithmetic")
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            add("direction:negative", "unary negative", "direction")
    return sorted(found.values(), key=lambda x: x["node_key"])


def validate_knowledge_model(model: Mapping[str, Any], *, expression: str,
                             page_stores: Mapping[str, Any] | None = None,
                             human_reviews: Mapping[str, Any] | None = None) -> dict:
    errors: list[str] = []
    if model.get("schema") != "certalpha-knowledge-provenance-v1":
        errors.append("schema_invalid")
    claims = model.get("claims")
    attrs = model.get("expression_attributions")
    if not isinstance(claims, list) or not claims:
        claims = []
        errors.append("claims_required")
    if not isinstance(attrs, list) or not attrs:
        attrs = []
        errors.append("expression_attributions_required")

    claim_reports = [validate_claim(c, page_stores=page_stores,
                                    human_reviews=human_reviews,
                                    expression=expression)
                     if isinstance(c, Mapping)
                     else {"ok": False, "claim_id": "", "claim_type": "",
                           "errors": ["claim_not_object"]}
                     for c in claims]
    errors.extend(f"claim[{idx}]:{err}" for idx, rep in enumerate(claim_reports)
                  for err in rep.get("errors", []))
    claim_by_id: dict[str, Mapping[str, Any]] = {}
    for idx, claim in enumerate(claims):
        if not isinstance(claim, Mapping):
            continue
        cid = str(claim.get("claim_id") or "")
        if cid in claim_by_id:
            errors.append(f"claim[{idx}]:duplicate_claim_id")
        elif cid:
            claim_by_id[cid] = claim
    # Resolve synthesis links only after all IDs are known.
    for idx, claim in enumerate(claims):
        if isinstance(claim, Mapping) and claim.get("claim_type") == "LITERATURE_SYNTHESIS":
            ids = [str(x) for x in claim.get("supporting_claim_ids") or []]
            if any(cid not in claim_by_id for cid in ids):
                errors.append(f"claim[{idx}]:synthesis_support_missing")
            if any(str(claim_by_id.get(cid, {}).get("claim_type")) not in PAPER_TYPES
                   for cid in ids):
                errors.append(f"claim[{idx}]:synthesis_support_not_paper_claim")

    try:
        inventory = expression_node_inventory(expression)
    except (SyntaxError, ValueError) as exc:
        inventory = []
        errors.append(f"expression_invalid:{exc}")
    inv_by_key = {x["node_key"]: x for x in inventory}
    attr_by_key: dict[str, Mapping[str, Any]] = {}
    for idx, attr in enumerate(attrs):
        if not isinstance(attr, Mapping):
            errors.append(f"attribution[{idx}]:not_object")
            continue
        for key in ATTRIBUTION_REQUIRED:
            if key not in attr:
                errors.append(f"attribution[{idx}]:{key}_missing")
        node_key = str(attr.get("node_key") or "")
        if node_key not in inv_by_key:
            errors.append(f"attribution[{idx}]:unknown_node_key")
        elif str(attr.get("node_text") or "") != inv_by_key[node_key]["node_text"]:
            errors.append(f"attribution[{idx}]:node_text_mismatch")
        if node_key in attr_by_key:
            errors.append(f"attribution[{idx}]:duplicate_node_key")
        elif node_key:
            attr_by_key[node_key] = attr
        ctype = str(attr.get("claim_type") or "")
        if ctype not in CLAIM_TYPES:
            errors.append(f"attribution[{idx}]:claim_type_invalid")
        ids = attr.get("claim_ids")
        if not isinstance(ids, list) or not ids:
            errors.append(f"attribution[{idx}]:claim_ids_required")
        else:
            linked = [claim_by_id.get(str(cid)) for cid in ids]
            if any(x is None for x in linked):
                errors.append(f"attribution[{idx}]:claim_id_unknown")
            elif ctype == "LITERATURE_SYNTHESIS":
                if not any(x.get("claim_type") == ctype for x in linked):
                    errors.append(f"attribution[{idx}]:claim_type_link_mismatch")
            elif any(str(x.get("claim_type")) != ctype for x in linked):
                errors.append(f"attribution[{idx}]:claim_type_link_mismatch")
        if ctype in ("AI_HYPOTHESIS", "SYSTEM_ADAPTATION", "UNSUPPORTED") \
                and attr.get("requires_revalidation") is not True:
            errors.append(f"attribution[{idx}]:revalidation_required")
    missing_nodes = sorted(set(inv_by_key) - set(attr_by_key))
    errors.extend(f"expression_node_unattributed:{key}" for key in missing_nodes)

    review_only = {
        "paper_claim_not_human_approved",
        "human_review_approval_untrusted",
    }
    non_review_errors = [
        error for error in errors
        if error.rsplit(":", 1)[-1] not in review_only
    ]
    status = ("verified" if not errors else
              "human_review_required" if not non_review_errors else
              "invalid")
    return {
        "ok": not errors,
        "status": status,
        "errors": errors,
        "claim_reports": claim_reports,
        "expression_inventory": inventory,
        "missing_expression_nodes": missing_nodes,
        "layer_counts": {ctype: sum(1 for c in claims
                                      if isinstance(c, Mapping)
                                      and c.get("claim_type") == ctype)
                         for ctype in CLAIM_TYPES},
        "attribution_layer_counts": {
            ctype: sum(1 for attr in attrs
                       if isinstance(attr, Mapping)
                       and attr.get("claim_type") == ctype)
            for ctype in CLAIM_TYPES
        },
    }


__all__ = [
    "CLAIM_TYPES", "CLAIM_ROLES", "PAPER_TYPES", "ENTAILMENT_LABELS",
    "HUMAN_REVIEW_STATUSES", "CLAIM_REQUIRED", "ATTRIBUTION_REQUIRED",
    "write_pdf_page_store", "read_pdf_page_store", "validate_claim",
    "expression_node_inventory", "validate_knowledge_model",
    "claim_review_key", "read_claim_reviews", "append_claim_review",
    "InteractiveClaimReviewAuthorization", "claim_review_challenge",
    "request_interactive_claim_review_authorization",
]
