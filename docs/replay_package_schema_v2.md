# Replay package schema v2

## Purpose and boundary

The v2 package carries evidence created by an already completed replay run. It
does not authorize a run, score an outer fold, or read any label. Collection
and verification are separate from publication into a canonical batch tree.

## External manifest

The manifest is stored beside the ZIP. It is not embedded in the ZIP because
`zip_sha256` must hash the final raw ZIP bytes. Required fields are:

| Field | Meaning |
| --- | --- |
| `schema` | `replay-package-manifest-v2` |
| `zip_sha256` | Manifest copy of the raw ZIP SHA-256; checked against external authority |
| `zip_bytes` | Raw ZIP size |
| `content_tree_sha256` | SHA-256 of canonical sorted file records |
| `files` | Exact ZIP file set with `rel`, `bytes`, and `sha256` |
| `protocol_sha256` | Full canonical protocol digest |
| `protocol_short_id` | First 12 characters of the protocol digest |
| `directory_id` | Actual batch directory name |
| `run_id` | Independently minted run id from the launch receipt |
| `legacy_trial_id` | Historical `sha256(protocol_hash_text)[:12]` value |
| `host` | Collection hostname and platform disclosure |
| `fold` | Collected fold number |

`content_tree_sha256` hashes compact canonical JSON containing the sorted
`rel`, `bytes`, and `sha256` records. It compares content across archives even
when ZIP metadata differs. It does not replace the raw ZIP SHA gate.

The manifest and ZIP can travel through the same channel, so the manifest's
own `zip_sha256` is an integrity copy rather than independent authority. Every
verify, attest, plan, and apply command requires `--expect-zip-sha256`, copied
from the collector output or another separately authenticated channel.

## Required v7 evidence

Every future v7 return contains all files below plus every regular file under
the selected fold directory:

1. `protocol_manifest.json`
2. `nested_score_once.jsonl`
3. `environment.json`
4. `batch_data_manifest.json`
5. `source_snapshot.zip`
6. `launch_receipt.json`

A8-4 has no original launch receipt. Its status is permanently disclosed as
`ABSENT_AT_SOURCE`; no receipt may be reconstructed after the run.

## Validation and publication

The verifier rejects missing raw ZIP authority, manifest extras or omissions,
duplicate names, case collisions, `..`, absolute paths, Windows drive paths,
UNC paths, backslashes, NULs, overlong paths, encrypted entries, symlinks,
special files, excessive member counts, excessive sizes, and excessive
compression ratios. It streams every member through CRC, byte count, and
SHA-256 checks.

Publication extracts only manifest-listed members into a new sibling staging
directory. The final directory appears through one atomic rename after every
check passes. An existing destination is an error. Conflict suffixes such as
`.cloud` are not part of this protocol.

## Run identity

The identity namespaces are intentionally separate:

```text
protocol_sha256  = canonical digest of protocol JSON
protocol_short_id = protocol_sha256[:12]
run_id            = independent random run identifier
directory_id      = explicit storage directory identifier
legacy_trial_id   = sha256(protocol_sha256 text)[:12]
```

Future `launch_receipt.json` must contain these fields at the root or under an
`identity` object. The collector validates all derivations and binds the
receipt to the current protocol and directory.
