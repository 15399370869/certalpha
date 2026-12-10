"""Read-only cross-encoder NLI conflict audit for retrieved RAG excerpts.

This module answers one question only: *do two retrieved candidate claims look
contradictory to a cross-encoder NLI model?*  It never deletes, demotes, merges
or rewrites corpus content, and it never upgrades a claim to formal evidence.
Every pair is a review lead with ``retrieval_action="NONE"``.
"""
from __future__ import annotations

import hashlib
from typing import Any, Iterable, Mapping, Sequence

from .rag_claims import build_claim_table

SCHEMA = "rag-conflict-report/v1"
DEFAULT_MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
DEFAULT_THRESHOLD = 0.5
WARNING = ("冲突审计仅供人工复核；NLI 标签是概率判断，不是事实认定；"
           "本报告不删除、不降权、不改写任何语料。")

CANONICAL_LABELS = ("ENTAILED", "NEUTRAL", "CONTRADICTED")
_LABEL_ALIASES = {
    "entailment": "ENTAILED",
    "entailed": "ENTAILED",
    "neutral": "NEUTRAL",
    "contradiction": "CONTRADICTED",
    "contradicted": "CONTRADICTED",
}


class NLIUnavailable(RuntimeError):
    """Raised when a real cross-encoder cannot be loaded or is unsupported."""


def _canonical_label(raw: Any, *, model_name: str) -> str:
    key = str(raw or "").strip().lower()
    if key in _LABEL_ALIASES:
        return _LABEL_ALIASES[key]
    raise NLIUnavailable(
        f"cross-encoder {model_name!r} has unsupported label {raw!r}; "
        "expected entailment/neutral/contradiction")


class CrossEncoderNLI:
    """Small transformers cross-encoder wrapper with strict label validation."""

    def __init__(self, model_name: str = DEFAULT_MODEL, *,
                 device: str = "cpu", max_length: int = 512,
                 batch_size: int = 16):
        if not 64 <= max_length <= 1024:
            raise ValueError("max_length outside permitted bounds")
        if not 1 <= batch_size <= 64:
            raise ValueError("batch_size outside permitted bounds")
        try:
            import torch
            from transformers import (AutoModelForSequenceClassification,
                                      AutoTokenizer)
        except ImportError as exc:  # pragma: no cover - dependency-specific
            raise NLIUnavailable(
                "cross-encoder dependencies missing: install transformers and torch"
            ) from exc

        self._torch = torch
        self.model_name = model_name
        self.model_source = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name)
        except Exception as exc:  # network/cache/config failures
            raise NLIUnavailable(
                f"cannot load cross-encoder {model_name!r}: {exc}") from exc
        self.model.to(device)
        self.model.eval()
        config = self.model.config
        id2label = getattr(config, "id2label", {}) or {}
        self.id2label = {int(k): _canonical_label(v, model_name=model_name)
                         for k, v in id2label.items()}
        if sorted(self.id2label.values()) != sorted(CANONICAL_LABELS):
            raise NLIUnavailable(
                f"cross-encoder {model_name!r} must expose exactly the three "
                f"NLI labels, got {sorted(self.id2label.values())}")
        self.model_id = str(getattr(config, "_name_or_path", "") or model_name)
        self.revision = str(getattr(config, "_commit_hash", "") or "")
        self.fingerprint = (f"{self.model_id}@{self.revision}"
                            if self.revision else self.model_id)

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[dict]:
        """Return one label/probability record per (premise, hypothesis) pair."""
        if not pairs:
            return []
        if any(not str(a or "").strip() or not str(b or "").strip()
               for a, b in pairs):
            raise ValueError("NLI premise and hypothesis must be non-empty")
        out: list[dict] = []
        torch = self._torch
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start:start + self.batch_size]
            encoded = self.tokenizer(
                [str(a) for a, _ in batch], [str(b) for _, b in batch],
                return_tensors="pt", truncation=True, padding=True,
                max_length=self.max_length)
            encoded = {k: v.to(self.model.device) for k, v in encoded.items()}
            with torch.no_grad():
                logits = self.model(**encoded).logits
            probs = torch.softmax(logits, dim=-1).cpu().tolist()
            for row in probs:
                scores = {self.id2label[i]: float(row[i])
                          for i in range(len(row))}
                label = max(scores, key=scores.get)
                out.append({
                    "label": label,
                    "scores": {k: round(v, 6) for k, v in scores.items()},
                    "model_id": self.model_id,
                    "model_revision": self.revision,
                    "model_fingerprint": self.fingerprint,
                })
        return out

    def metadata(self) -> dict:
        return {
            "backend": "transformers_cross_encoder",
            "model_id": self.model_id,
            "model_source": self.model_source,
            "model_revision": self.revision,
            "model_fingerprint": self.fingerprint,
            "labels": list(CANONICAL_LABELS),
            "max_length": self.max_length,
            "batch_size": self.batch_size,
        }


def _pair_id(a: Mapping[str, Any], b: Mapping[str, Any]) -> str:
    raw = f"{a.get('claim_id', '')}|{b.get('claim_id', '')}".encode("utf-8")
    return "CFL-" + hashlib.sha256(raw).hexdigest()[:16]


def _claim_ref(claim: Mapping[str, Any]) -> dict:
    return {
        "claim_id": claim.get("claim_id", ""),
        "doc": claim.get("doc", ""),
        "section": claim.get("section", ""),
        "quote": claim.get("quote", ""),
        "quote_offsets": list(claim.get("quote_offsets") or []),
        "page_number": claim.get("page_number"),
        "page_locator": claim.get("page_locator", ""),
        "page_verified": bool(claim.get("page_verified", False)),
        "claim_role": claim.get("claim_role", ""),
    }


def _is_conditional_caveat(a: Mapping[str, Any],
                           b: Mapping[str, Any]) -> bool:
    """Risk caveats are conditions, not necessarily factual conflicts."""
    roles = {str(a.get("claim_role") or ""),
             str(b.get("claim_role") or "")}
    return ("FAILURE_CONDITION" in roles
            and bool(roles & {"EMPIRICAL_RESULT", "METHOD_SPECIFICATION",
                              "DATA_SCOPE", "OTHER"}))


def _iter_pairs(claims: Sequence[Mapping[str, Any]], *,
                same_doc: bool) -> Iterable[tuple[Mapping[str, Any],
                                                  Mapping[str, Any]]]:
    for i, left in enumerate(claims):
        for right in claims[i + 1:]:
            if not same_doc and left.get("doc") == right.get("doc"):
                continue
            yield left, right


def audit_conflicts(packet: Mapping[str, Any], scorer: Any, *,
                    threshold: float = DEFAULT_THRESHOLD,
                    max_claims: int = 40, max_per_doc: int = 8,
                    max_pairs: int = 50,
                    same_doc: bool = False,
                    bidirectional: bool = True,
                    include_all: bool = False) -> dict:
    """Score candidate claim pairs; report contradictions only by default.

    ``scorer`` must expose ``score_pairs(list[(premise, hypothesis)])`` and
    ``metadata()``.  The packet is never mutated.
    """
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be between 0 and 1")
    if max_claims < 2 or max_per_doc < 1 or max_pairs < 1:
        raise ValueError("audit limits must be positive")

    table = build_claim_table(dict(packet), max_claims=max_claims,
                              max_per_doc=max_per_doc)
    claims = list(table.get("claims") or [])
    pairs = list(_iter_pairs(claims, same_doc=same_doc))
    truncated = len(pairs) > max_pairs
    pairs = pairs[:max_pairs]

    forward_pairs = [(a["quote"], b["quote"]) for a, b in pairs]
    scored = (scorer.score_pairs(forward_pairs) if forward_pairs else [])
    reverse_scored = (scorer.score_pairs([(b["quote"], a["quote"])
                                           for a, b in pairs])
                      if bidirectional and pairs else [])
    if len(scored) != len(pairs) or (bidirectional and
                                     len(reverse_scored) != len(pairs)):
        raise RuntimeError("NLI scorer returned a mismatched number of records")

    findings, caveats, all_scored = [], [], []
    for idx, (left, right) in enumerate(pairs):
        fwd = scored[idx]
        rev = reverse_scored[idx] if bidirectional else None
        contradiction = max(float(fwd["scores"].get("CONTRADICTED", 0.0)),
                            float((rev or {}).get("scores", {}).get(
                                "CONTRADICTED", 0.0)))
        entailment = max(float(fwd["scores"].get("ENTAILED", 0.0)),
                         float((rev or {}).get("scores", {}).get(
                             "ENTAILED", 0.0)))
        if contradiction >= threshold:
            label = "CONTRADICTED"
        elif entailment >= threshold:
            label = "ENTAILED"
        else:
            label = "NEUTRAL"
        caveat = label == "CONTRADICTED" and _is_conditional_caveat(left, right)
        record = {
            "pair_id": _pair_id(left, right),
            "label": "CONDITIONAL_CAVEAT" if caveat else label,
            "nli_label": label,
            "conflict_kind": ("CONDITIONAL_CAVEAT" if caveat
                              else "DIRECT" if label == "CONTRADICTED"
                              else "NONE"),
            "contradiction_score": round(contradiction, 6),
            "entailment_score": round(entailment, 6),
            "review_required": True,
            "retrieval_action": "NONE",
            "claim_a": _claim_ref(left),
            "claim_b": _claim_ref(right),
            "direction_scores": [fwd, rev] if rev else [fwd],
        }
        all_scored.append(record)
        if record["label"] == "CONTRADICTED":
            findings.append(record)
        elif record["label"] == "CONDITIONAL_CAVEAT":
            caveats.append(record)

    contradictions = [r for r in all_scored if r["label"] == "CONTRADICTED"]
    return {
        "schema": SCHEMA,
        "query": packet.get("query", ""),
        "corpus_version": packet.get("corpus_version", ""),
        "policy_version": packet.get("policy_version", ""),
        "warning": WARNING,
        "status": "CONTRADICTION_FOUND" if contradictions else "NO_CONTRADICTION",
        "claim_count": len(claims),
        "pair_count": len(pairs),
        "pairs_truncated": truncated,
        "max_pairs": max_pairs,
        "threshold": threshold,
        "same_doc": bool(same_doc),
        "bidirectional": bool(bidirectional),
        "contradiction_count": len(contradictions),
        "caveat_count": len(caveats),
        "findings": findings,
        "conditional_caveats": caveats,
        "scored_pairs": all_scored if include_all else None,
        "model": scorer.metadata(),
        "permissions": {
            "exploratory_context": True,
            "formal_claim_support": False,
            "corpus_mutation": False,
            "retrieval_rerank": False,
        },
    }


def render_conflict_report(report: Mapping[str, Any]) -> str:
    lines = [
        f"[Cross-Encoder NLI 冲突审计：{report.get('schema', SCHEMA)}] "
        f"{report.get('warning', WARNING)}",
        (f"查询: {report.get('query', '')}；候选主张="
         f"{report.get('claim_count', 0)}；配对={report.get('pair_count', 0)}；"
         f"直接矛盾={report.get('contradiction_count', 0)}；"
         f"条件性风险={report.get('caveat_count', 0)}"
         + ("（配对已截断）" if report.get("pairs_truncated") else "")),
        f"模型: {report.get('model', {}).get('model_fingerprint', '未标注')}；"
        f"阈值={report.get('threshold')}；"
        f"状态={report.get('status')}",
    ]
    for item in report.get("findings", []):
        a, b = item["claim_a"], item["claim_b"]
        lines.append(
            f"- [{item['pair_id']}] contradiction="
            f"{item['contradiction_score']:.4f} | {a['doc']} ↔ {b['doc']}"
            f"\n  A({a['claim_id']}): {a['quote']}"
            f"\n  B({b['claim_id']}): {b['quote']}")
    if not report.get("findings"):
        lines.append("(未发现达到阈值的直接矛盾对；不代表语料不存在矛盾。)")
    if report.get("caveat_count"):
        lines.append(f"(另有 {report['caveat_count']} 条条件性风险对，"
                     "已排除在直接矛盾之外；详见 JSON。)")
    lines.append("处理建议: 仅人工复核；不自动删除、不自动降权、不改变检索结果。")
    return "\n".join(lines)
