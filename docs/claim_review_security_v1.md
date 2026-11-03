# Claim-review security contract

## Purpose

A string such as `reviewer="alice"`, a self-reported
`human_review_status="HUMAN_APPROVED"`, or the old
`interactive_human=True` flag is **not** proof that a human checked a paper
claim.  Confirmation accepts a paper claim only when its approval is backed by
the signed append-only review ledger described here.

## Trusted approval flow

1. Set `CERTALPHA_CLAIM_REVIEW_KEY` to an external secret containing at least
   32 UTF-8 bytes.  Keep it outside the repository and do not expose it to the
   web service or model process.
2. Run `scripts/review_knowledge_claim.py` in a real interactive terminal.
3. Inspect the PDF page, exact quote, offsets, deterministic NLI result and
   engineering expression shown by the command.
4. Retype the exact nonce-bearing challenge.  The authorization expires after
   15 minutes and can be consumed only once.
5. The command appends a signed event and writes a new contract.  It never
   overwrites the input contract.

```powershell
$env:CERTALPHA_CLAIM_REVIEW_KEY = "<external-secret-at-least-32-bytes>"
.venv\Scripts\python.exe scripts\review_knowledge_claim.py `
  --contract <contract.json> `
  --claim-id KC1 `
  --reviewer <reviewer-id> `
  --decision HUMAN_APPROVED `
  --ledger certalpha_runs/claim_human_reviews.jsonl `
  --out <reviewed-contract.json>
```

## Cryptographic binding

The HMAC authorization and ledger event bind the decision to the reviewer,
claim id, full claim-review key, PDF hash, challenge nonce and issue time.  The
claim-review key itself binds the claim text/type/role, paper id, PDF hash,
page, section, exact quote and offsets, entailment label and financial-NLI
payload.  Changing any bound value invalidates the old approval.

Every event also binds the previous event hash.  Confirmation freezes the
ledger head in `knowledge_context.human_review_ledger_head_sha256`; a later
append, deletion, reorder, byte change, unsigned legacy event or HMAC-key
mismatch fails closed.  Replaying one authorization token is rejected both in
the current process and when the duplicate already exists in the ledger.

The reviewed contract also freezes, per paper claim, the
`claim_review_key`, `review_event_sha256` and `review_proof_sha256` under
`knowledge_context.claim_review_proofs[claim_id]`.  The proof hash includes the
current ledger head.  Therefore adding a later review intentionally invalidates
all earlier frozen proofs; `scripts/review_knowledge_claim.py` recomputes the
proof set when it creates the next append-only contract version.  A contract
without these per-claim proofs is not eligible for confirmation.

## Operational boundary

The HMAC key is an authorization boundary, not a repository configuration
value.  If the confirmation worker cannot access the correct external key,
signed events remain structurally readable but are deliberately treated as
untrusted.  Legacy `certalpha-claim-human-review-v1` events do not confer a
trusted approval and must be reviewed again under this contract.
