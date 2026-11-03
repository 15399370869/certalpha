# Replay evidence matrix v2

## Independent status axes

The matrix avoids collapsing distinct questions into one green flag:

| Axis | Question |
| --- | --- |
| `collection` | Are all three fold result files present and parseable? |
| `provenance` | Are environment, data lineage, source, and launch evidence present? |
| `protocol` | Do directory, protocol, data manifest, boundaries, summaries, and results agree? |
| `score_once` | Is each fold bound to exactly one authorization and one scored event? |
| `snapshot` | Is source content registered consistently for every returned fold? |
| `numerical_replay` | Did the replay match bitwise, diverge, or remain unknown? |
| `policy_verdict` | What governance conclusion follows from all axes? |

`PASS`, `PARTIAL`, `FAIL`, `BITWISE_MATCH`, `DIVERGED`, and `UNKNOWN` have
literal meanings. A partial provenance record is not promoted to complete.

Numerical statuses cannot be supplied as command-line fold flags. They must
come from either a `replay-numerical-evidence-v1` file whose own SHA is supplied
out of band and whose fold artifacts are individually hashed, or the immutable
R20 replay archive whose `INDEX.json` SHA is supplied out of band. Missing
hash-bound evidence yields `UNKNOWN`.

## Score-once binding

For every fold the verifier checks:

- exactly one `authorized` and one `scored` event for the protocol short id;
- `scored.result_hash` equals the current `outer_result.json` raw SHA;
- authorized refit prediction hashes equal the result's refit hashes;
- authorized inner protocol hash equals the frozen result recipe;
- fold summary metrics and window equal the hash-bound outer result;
- fold and protocol boundary fields agree.

## R20 policy

Numerical replay is monotone with respect to a discovered divergence. If any
fold has status `DIVERGED`, the batch verdict remains
`NUMERICAL_REPLAY_DIVERGED`. Later matching folds increase diagnostic evidence
but cannot reverse the verdict.

Evidence integrity remains an independent gate. A proven divergence combined
with missing provenance or snapshot evidence is reported as
`NUMERICAL_REPLAY_DIVERGED_EVIDENCE_INCOMPLETE`.

Snapshot ledger values are compared only under the same explicit content-tree
algorithm. Legacy raw ZIP SHA fields are never compared to content-tree
digests. Mixed or algorithm-free entries remain `PARTIAL` and block the
integrity gate.

For A8-4 the launch receipt is `ABSENT_AT_SOURCE`, so provenance remains
`PARTIAL`. Fold1 is the recorded divergence. Fold2 or fold3 bitwise matches do
not convert the batch into replay accepted status.

## Safe use

Evidence inspection reads only the supplied batch directory. It does not
import scoring modules, execute model code, or load label data. Reports should
be written outside the canonical batch tree unless a later governance action
explicitly authorizes publication.
