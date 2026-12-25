# A8-4 legacy snapshot ledger migration plan

## Current verified facts

The canonical `snapshot_sha_ledger.json` contains fold1 and fold3 legacy rows.
Both rows contain only a field named `sha256`, which has raw snapshot ZIP
semantics. Fold2 has no canonical row.

Read-only inspection of the original staging evidence gives:

| Fold | Raw snapshot ZIP SHA-256 | Bytes | `records-json-v1` content tree | Members |
| --- | --- | ---: | --- | ---: |
| fold1 | `e543f3ce60c36f4f2113cfea5c977611df894557559993ddd9b3377b1ea62bdb` | 1,288,766 | `beb55a6f3cf408999b7529c79939b375ac69210f81811cc8c3ac579417b6b5d2` | 510 |
| fold2 | `2a7024aecd3cec809d006077f30bcc9ef6b7595baffaecca10109573397d017f` | 1,288,766 | `beb55a6f3cf408999b7529c79939b375ac69210f81811cc8c3ac579417b6b5d2` | 510 |
| fold3/canonical | `2a7024aecd3cec809d006077f30bcc9ef6b7595baffaecca10109573397d017f` | 1,288,766 | `beb55a6f3cf408999b7529c79939b375ac69210f81811cc8c3ac579417b6b5d2` | 510 |

The older R20 verifier produced content-tree digest
`958d27c2be6eade4d4233260f8f04376e9ba7b9916af781e1d5fe416bfc3b125`
using a different serialization algorithm. Both algorithms agree at the member
level; their digest strings are intentionally not interchangeable.

The canonical fold1 legacy row currently records raw SHA `2a7024...`, while
the original fold1 return snapshot raw SHA is `e543f3...`. Their 510 member
records are identical. A migration must preserve both the original raw return
SHA and the common content-tree identity rather than copying the current
legacy fold1 value forward as if it were the return raw SHA.

## Required migration transaction

The migration must update all three folds in one compare-and-swap transaction:

1. bind the current canonical ledger raw SHA as the expected old value;
2. bind each source evidence-matrix file by an independently supplied SHA;
3. re-open each original snapshot ZIP and recompute `records-json-v1`;
4. require all three content-tree digests and member counts to match;
5. retain each fold's real raw snapshot SHA and return-package SHA separately;
6. write `content_tree_algorithm: records-json-v1` on every row;
7. atomically replace the entire ledger only if the expected old SHA still
   matches;
8. rerun the evidence matrix and require snapshot `PASS` before considering the
   migration complete.

## Governance boundary

No automatic legacy apply command is provided. A8-4 lacks an original launch
receipt, and its v6 evidence matrices were produced before the v7 identity
schema. The implemented v7 publication tool therefore blocks this ledger with
`legacy snapshot ledger requires whole-ledger migration`. Applying the legacy
migration requires a separate prospective ruling that identifies the three
source matrices and their out-of-band SHA values.
