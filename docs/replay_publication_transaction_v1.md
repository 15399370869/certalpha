# Replay evidence publication transaction v1

## Goal

This transaction publishes one verified return's source-snapshot evidence into
`snapshot_sha_ledger.json`. It does not publish model outputs, score a fold, or
authorize a cloud run.

## Two-phase workflow

### Plan

`retired_source_replay_publish.py plan` performs all of the following without modifying
the canonical batch:

1. verifies the raw return ZIP SHA and exact v2 manifest member set;
2. extracts into an isolated temporary directory;
3. validates the launch receipt identity;
4. binds protocol, protocol short id, run id, directory id, and legacy id;
5. verifies the source snapshot ZIP and every protocol code hash;
6. calculates raw and content-tree hashes for the package and source snapshot;
7. reads the current canonical ledger and records its raw expected SHA;
8. emits a deterministic, hash-protected `ADD` or `NOOP` plan.

Example:

```text
python scripts/retired_source_replay_publish.py plan BATCH RETURN.zip RETURN.MANIFEST.json \
  --expect-zip-sha256 SHA_PRINTED_BY_COLLECTOR --output PLAN.json
```

### Apply

`apply` re-verifies the return and plan. It acquires an exclusive lock in the
batch directory, recalculates the complete plan against the current ledger,
and rejects any concurrent change. An `ADD` writes a new file in the same
directory, flushes it, atomically replaces the ledger, and verifies the final
SHA. A repeated identical return produces `NOOP`.

```text
python scripts/retired_source_replay_publish.py apply BATCH RETURN.zip RETURN.MANIFEST.json PLAN.json \
  --expect-zip-sha256 SHA_PRINTED_BY_COLLECTOR
```

## Ledger entry

The new fold entry records:

- raw source snapshot SHA and byte count;
- source snapshot content-tree SHA;
- raw return package SHA;
- return package content-tree SHA;
- external manifest SHA;
- independent run id;
- source marker `verified-return-v7`.

Existing conflicting fold entries fail closed. Existing entries with matching
authenticated fields yield `NOOP`.

The planner rejects a ledger containing legacy entries without
`content_tree_algorithm=records-json-v1`. A whole-ledger migration must precede
any single-fold v7 publication, preventing raw ZIP hashes and content-tree
hashes from being silently mixed.

## A8-4 boundary

A8-4 is a legacy v6 return and has no original launch receipt. The v1
transaction accepts only v7 packages with an authentic launch receipt, so it
cannot be used to manufacture a fold2 ledger entry from incomplete historical
metadata. A separate reviewed legacy migration decision is required if the
verified A8-4 staging evidence is to be published.
