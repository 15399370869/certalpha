"""Build an isolated, non-executable GitHub formula search-start catalogue.

This prepares exploration input only. It does not alter the registered formal
campaign, assign economic hypotheses, import upstream modules, or accept a factor.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from certalpha.evaluation_protocol import content_hash
from certalpha.factor_search.static_checks import static_check


ROOT = Path(__file__).resolve().parents[1] / "external_factor_registry"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_catalog(root: Path = ROOT) -> dict:
    cards_root = root / "source_cards"
    index = json.loads((cards_root / "index.json").read_text(encoding="utf-8"))
    if index.get("index_sha256") != content_hash({
            k: v for k, v in index.items() if k != "index_sha256"}):
        raise RuntimeError("external source index hash mismatch")
    licenses = json.loads((root / "license_register.json").read_text(encoding="utf-8"))
    licensed = {x["library"]: x for x in licenses["records"]
                if x.get("spdx") in {"MIT", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0"}}
    seeds = []
    blocked = []
    seen_rank = set()
    for item in index["items"]:
        candidate_id = str(item["candidate_id"])
        path = cards_root / item["path"]
        card = json.loads(path.read_text(encoding="utf-8"))
        body = {k: v for k, v in card.items() if k != "source_card_sha256"}
        if (card.get("source_card_sha256") != content_hash(body) or
                card["candidate"]["candidate_id"] != candidate_id or
                card.get("source_card_sha256") != item.get("source_card_sha256")):
            raise RuntimeError(f"external source card identity mismatch: {candidate_id}")
        if item["import_status"] != "TRANSLATABLE":
            blocked.append({"candidate_id": candidate_id, "reason": "translation_blocked"})
            continue
        source = card["source"]
        license_record = licensed.get(source["library"])
        if not license_record:
            blocked.append({"candidate_id": candidate_id, "reason": "license_unapproved"})
            continue
        license_path = (root / "raw_sources" / source["library"] /
                        source["commit"] / "LICENSE.txt")
        if _sha(license_path) != license_record["license_sha256"]:
            raise RuntimeError(f"license hash mismatch: {candidate_id}")
        candidate = card["candidate"]
        if (candidate.get("source_status") != "EXTERNAL_UNVERIFIED" or
                "search_seed" not in candidate.get("library_roles", [])):
            blocked.append({"candidate_id": candidate_id, "reason": "not_an_unverified_search_seed"})
            continue
        check = static_check(candidate["expression"])
        if not check.get("ok"):
            blocked.append({"candidate_id": candidate_id,
                            "reason": "certalpha_static_check:" + str(check.get("reason"))})
            continue
        rank_hash = card["semantic_identity"]["rank_semantic_hash"]
        if rank_hash in seen_rank:
            blocked.append({"candidate_id": candidate_id, "reason": "rank_semantic_duplicate"})
            continue
        seen_rank.add(rank_hash)
        seeds.append({
            "candidate_id": candidate_id,
            "source_status": "EXTERNAL_UNVERIFIED",
            "expression": candidate["expression"],
            "direction": candidate["direction"],
            "family": candidate["family"],
            "source_card_sha256": card["source_card_sha256"],
            "source_commit": source["commit"],
            "license": license_record["spdx"],
            "rank_semantic_hash": rank_hash,
            "economic_hypothesis_status": "not_registered",
            "permitted_use": "exploration_search_start_only",
        })
    body = {
        "schema_version": "certalpha-external-search-seeds/1.0.0",
        "source_index_sha256": index["index_sha256"],
        "seed_count": len(seeds), "blocked_count": len(blocked),
        "seeds": seeds, "blocked": blocked,
        "execution_policy": "formula_text_only; no upstream Python execution",
        "claim_boundary": (
            "Seeds are exploratory starting expressions. No source formula is an accepted "
            "factor or proof of an economic hypothesis. Formal search campaigns must "
            "freeze a new protocol before consuming this catalogue."),
    }
    return {**body, "catalog_sha256": content_hash(body)}


if __name__ == "__main__":
    result = build_catalog()
    target = ROOT / "search_seed_catalog.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"seed_count": result["seed_count"],
                      "blocked_count": result["blocked_count"],
                      "catalog_sha256": result["catalog_sha256"]}, ensure_ascii=False))
