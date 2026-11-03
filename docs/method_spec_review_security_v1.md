# Paper method-spec review security v1

## Trust boundary

A method specification is not human-approved merely because a caller supplies
`reviewer="..."` or writes `human_review_status=HUMAN_APPROVED`. A trusted
review requires all of the following:

1. The spec and exact PDF page store pass deterministic validation.
2. `CERTALPHA_METHOD_REVIEW_KEY` is provided from outside the repository and
   contains at least 32 UTF-8 bytes. Do not commit this value. The confirmation
   worker must receive the same key; rotating it invalidates prior approvals
   until they are reviewed again under the new key.
3. The review CLI runs with interactive stdin and stdout attached to a TTY.
4. The reviewer sees the critical method fields, PDF SHA-256, spec SHA-256 and
   all missing fields, then retypes the displayed spec-bound challenge exactly.
5. The append-only ledger event contains `authorization=INTERACTIVE_HUMAN`, a
   challenge binding, an external-key HMAC signature and the hash-chain links.

Redirected input, a missing external key, a forged authorization object, a
replayed authorization token, a stale authorization, an invalid ledger chain,
or an unsigned legacy event all fail closed. Legacy events remain readable for
audit history but do not satisfy human approval.

## Interactive use

Set the secret only in the review/confirmation environment, then run:

```powershell
$env:CERTALPHA_METHOD_REVIEW_KEY = "<at-least-32-byte-external-secret>"
.venv\Scripts\python.exe scripts\review_paper_method_spec.py `
  data\rag_pdfs\paper.pdf.method_spec.json `
  --page-store data\rag_pdfs\paper.pdf.pages.json `
  --reviewer "reviewer-id" --decision HUMAN_APPROVED `
  --note "Checked every populated field and source location against the PDF"
```

Do not pipe a phrase into the command. Non-interactive execution is refused.

## Confirmation freeze proof

`read_method_spec_reviews()` returns the verified ledger `head_sha256` and the
latest event for each method-spec review key. `validate_paper_method_spec()`
returns these freeze-ready fields:

- `method_spec_review_key`
- `review_event_sha256`
- `review_ledger_head_sha256`
- `review_proof_sha256`

The confirmation contract should freeze all four. Changing the spec, PDF,
decision event, or any later ledger entry changes at least one proof value and
therefore requires a new confirmation run ID.
