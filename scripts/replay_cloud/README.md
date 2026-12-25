# Replay return v7

These commands collect and verify existing replay evidence. They do not train,
score, read labels, or launch cloud work.

`collect_replay_v7.py` requires the fold directory plus six batch-level files:
`protocol_manifest.json`, `nested_score_once.jsonl`, `environment.json`,
`batch_data_manifest.json`, `source_snapshot.zip`, and `launch_receipt.json`.
Missing files fail collection. A8-4 predates v7 and its absent launch receipt
must remain disclosed as `ABSENT_AT_SOURCE`; do not synthesize one.

Example for a future authorized run:

```text
python scripts/replay_cloud/collect_replay_v7.py /path/to/batch 1 /path/to/out
python scripts/replay_cloud/verify_return_v7.py return.zip return.MANIFEST.json \
  --expect-zip-sha256 SHA_PRINTED_BY_COLLECTOR
```

The collector prints the raw ZIP SHA for transfer through an independent
channel. The external manifest contains a matching integrity copy, exact member
set, per-file byte counts and hashes, content-tree SHA, host data, protocol
digest, directory id, and fold number. Existing output files are never
overwritten.
