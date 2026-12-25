"""Build the isolated Qlib/RD-Agent formula registry without executing upstream code."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from certalpha.evaluation_protocol import content_hash
from certalpha.external_factor_registry import (
    SourceDescriptor,
    extract_literal_catalog,
    make_source_card,
    sha256_file,
    write_cards,
)
from certalpha.factor_diversity import expression_similarity


ROOT = Path(__file__).resolve().parent.parent
QLIB_COMMIT = "54355232463878d2eebb91fe0ee5fa7fa1f5976c"
RD_COMMIT = "484776c211e4fbbeef03e0ec00d6bbee7362a4f4"


def _family(name: str) -> str:
    n = name.upper()
    if any(x in n for x in ("ROC", "MA", "BETA", "RSQR", "RESI", "RSV", "IMAX", "IMIN", "IMXD")):
        return "momentum_or_trend"
    if any(x in n for x in ("STD", "WVMA", "KLEN")):
        return "volatility"
    if n.startswith(("VMA", "VSTD", "VSUM", "VOLUME")):
        return "volume_or_liquidity"
    if any(x in n for x in ("CORR", "CORD")):
        return "price_volume_interaction"
    if n.startswith("K"):
        return "candlestick"
    return "technical"


def build(registry_root: Path) -> dict:
    qroot = registry_root / "raw_sources" / "qlib" / QLIB_COMMIT
    rroot = registry_root / "raw_sources" / "rd_agent" / RD_COMMIT
    qsrc, qlic = qroot / "loader.py.txt", qroot / "LICENSE.txt"
    rsrc, rlic = rroot / "qlib.py.txt", rroot / "LICENSE.txt"
    for path in (qsrc, qlic, rsrc, rlic):
        if not path.is_file():
            raise FileNotFoundError(path)
    if "MIT License" not in qlic.read_text(encoding="utf-8"):
        raise RuntimeError("Qlib license is not the pinned MIT notice")
    if "MIT License" not in rlic.read_text(encoding="utf-8"):
        raise RuntimeError("RD-Agent license is not the pinned MIT notice")

    # RD-Agent publishes literal ALPHA20/ALPHA158 dictionaries.  They are
    # extracted statically.  Qlib's loader builds Alpha158 with Python loops;
    # its source is never run.  We cross-reference the same public formula
    # names/strings from RD-Agent and disclose this derivation on every Qlib card.
    catalogs = extract_literal_catalog(rsrc, ("ALPHA20", "ALPHA158"))
    rd = SourceDescriptor(
        library="rd_agent", repository_url="https://github.com/microsoft/RD-Agent",
        commit=RD_COMMIT, source_relpath="rdagent/utils/qlib.py", license_id="MIT",
        license_relpath="LICENSE", extraction_method="static_ast_literal_dict")
    ql = SourceDescriptor(
        library="qlib", repository_url="https://github.com/microsoft/qlib",
        commit=QLIB_COMMIT, source_relpath="qlib/contrib/data/loader.py", license_id="MIT",
        license_relpath="LICENSE",
        extraction_method="qlib_loader_semantics_cross_referenced_to_rd_agent_static_catalog")
    cards = []
    for catalog, values in catalogs.items():
        for name, expression in sorted(values.items()):
            cards.append(make_source_card(
                descriptor=rd, source_file=rsrc, license_file=rlic, catalog=catalog,
                upstream_name=name, expression=expression, family=_family(name)))
            if catalog == "ALPHA158":
                card = make_source_card(
                    descriptor=ql, source_file=qsrc, license_file=qlic, catalog=catalog,
                    upstream_name=name, expression=expression, family=_family(name))
                card["translation"]["translation_notes"].append(
                    "Qlib constructs Alpha158 through source loops; formula text was cross-referenced "
                    "against RD-Agent's public literal catalog and not obtained by executing Qlib.")
                # Rehash after the explicit derivation disclosure.
                body = {k: v for k, v in card.items() if k != "source_card_sha256"}
                card["source_card_sha256"] = content_hash(body)
                cards.append(card)
    cards_root = registry_root / "source_cards"
    index = write_cards(cards, cards_root)
    translatable = [c for c in cards if c["import_status"] == "TRANSLATABLE"]
    groups = {}
    for identity_key in ("exact_hash", "algebraic_hash", "rank_semantic_hash"):
        bucket = {}
        for card in translatable:
            value = card["semantic_identity"][identity_key]
            bucket.setdefault(value, []).append(card["candidate"]["candidate_id"])
        groups[identity_key] = [
            {"hash": key, "candidate_ids": sorted(ids)}
            for key, ids in sorted(bucket.items()) if len(ids) > 1]
    window_neighbours = []
    for i, left in enumerate(translatable):
        for right in translatable[i + 1:]:
            # Exact/rank duplicates are already represented compactly above.
            if left["semantic_identity"]["rank_semantic_hash"] == \
                    right["semantic_identity"]["rank_semantic_hash"]:
                continue
            similarity = expression_similarity(
                left["candidate"]["expression"], right["candidate"]["expression"])
            if similarity["window_neighbour"] and similarity["operator_jaccard"] >= .8:
                window_neighbours.append({
                    "left": left["candidate"]["candidate_id"],
                    "right": right["candidate"]["candidate_id"],
                    "operator_jaccard": similarity["operator_jaccard"],
                    "window_distance_linf": similarity["window_distance_linf"],
                })
    dedup = {
        "schema_version": "certalpha-external-expression-dedup/1.0.0",
        "candidate_count": len(translatable),
        "duplicate_groups": groups,
        "window_neighbours": window_neighbours,
        "claim_boundary": "Expression similarity does not establish output or predictive equivalence.",
    }
    dedup["report_sha256"] = content_hash(dedup)
    (registry_root / "expression_dedup_report.json").write_text(
        json.dumps(dedup, ensure_ascii=False, indent=2), encoding="utf-8")
    licenses = {
        "schema_version": "certalpha-external-license-register/1.0.0",
        "records": [
            {"library": "qlib", "commit": QLIB_COMMIT, "spdx": "MIT",
             "license_sha256": sha256_file(qlic), "notice_preserved": True,
             "scope_note": "Repository code license; data, papers and model weights require separate review."},
            {"library": "rd_agent", "commit": RD_COMMIT, "spdx": "MIT",
             "license_sha256": sha256_file(rlic), "notice_preserved": True,
             "scope_note": "Repository code license; data, papers and model weights require separate review."},
        ],
        "policy": {
            "permissive": "retain copyright and license notice",
            "gpl": "manual combination and distribution review required",
            "no_license": "copying and redistribution prohibited by default",
            "separate_subjects": ["formula", "code", "data", "model_weights"],
        },
    }
    licenses["register_sha256"] = content_hash(licenses)
    (registry_root / "license_register.json").write_text(
        json.dumps(licenses, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "cards": index["count"],
        "translatable": sum(c["import_status"] == "TRANSLATABLE" for c in cards),
        "blocked": sum(c["import_status"] != "TRANSLATABLE" for c in cards),
        "index_sha256": index["index_sha256"],
        "execution_policy": "external source stored as .txt; no import/eval/exec",
    }
    (registry_root / "import_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT / "external_factor_registry")
    args = parser.parse_args()
    print(json.dumps(build(args.root), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
