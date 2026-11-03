from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_noninteractive_process_cannot_human_approve(tmp_path: Path):
    contract = {
        "knowledge_model": {
            "claims": [{
                "claim_id": "KC1",
                "claim_text": "paper claim",
                "claim_type": "PAPER_EXPLICIT",
                "claim_role": "ECONOMIC_MECHANISM",
                "paper_id": "paper:1",
                "pdf_sha256": "a" * 64,
                "page_number": 1,
                "section": "Results",
                "quote": "text",
                "quote_offsets": [0, 4],
                "retrieval_score": 1.0,
                "entailment_label": "ENTAILED",
                "human_review_status": "PENDING",
            }]
        }
    }
    src = tmp_path / "contract.json"
    ledger = tmp_path / "reviews.jsonl"
    out = tmp_path / "reviewed.json"
    src.write_text(json.dumps(contract), encoding="utf-8")
    proc = subprocess.run([
        sys.executable, str(ROOT / "scripts" / "review_knowledge_claim.py"),
        "--contract", str(src), "--claim-id", "KC1",
        "--decision", "HUMAN_APPROVED", "--reviewer", "robot",
        "--ledger", str(ledger), "--out", str(out),
    ], cwd=ROOT, input="", text=True, capture_output=True, check=False)
    assert proc.returncode != 0
    assert "interactive terminal" in (proc.stdout + proc.stderr)
    assert not ledger.exists()
    assert not out.exists()

