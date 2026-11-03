#!/usr/bin/env bash
# R20-1 实弹: 三包 v2 验证。fold1/fold3 → 全新临时 canonical; fold2 → 真 canonical --publish。
set -u
cd "/d/Quantity Finance/ai挖掘因子"
PY="/d/Quantity Finance/ai挖掘因子/certalpha/.venv/Scripts/python.exe"
RC="task5_data/收件_replay"
EV="$RC/evidence_0925"
BATCH=$("$PY" -X utf8 -c "import json,os;m=json.load(open(r'$RC/replay_fold1_return_v6.MANIFEST.json',encoding='utf-8'));print(os.path.basename(m['batch_dir']))")
echo "batch=$BATCH"

for F in 1 3; do
  echo "── fold$F (temp canonical, staging-only)"
  TMP="$RC/r20_test_run_fold$F"
  rm -rf "$TMP"; mkdir -p "$TMP/nested/batches"
  "$PY" -X utf8 wt_r20/scripts/task5_replay_verify_v2.py \
    "$RC/replay_fold${F}_return_v6.true.zip" "$RC/replay_fold${F}_return_v6.MANIFEST.json" \
    "$F" "$( [ $F = 1 ] && echo 1725ce837169f524d9c66b0f7837e237b5b71acf134e3ac176c79e077e65d4d7 || echo 3ab8f2cc8abbd2b77fb6d569b95fdc8bf3bdd23c442dd1896128ece971cdedea )" \
    --external "nested/batches/$BATCH/protocol_manifest.json=$EV/fold$F/protocol_manifest.json" \
    --external "nested/batches/$BATCH/nested_score_once.jsonl=$EV/fold$F/score_once.jsonl" \
    --root "$TMP" || echo "  fold$F exit=$?"
done

echo "── fold2 (真 canonical, --publish)"
"$PY" -X utf8 wt_r20/scripts/task5_replay_verify_v2.py \
  "$RC/staging_fold2/replay_fold2_return_v6.true.zip" "$RC/replay_fold2_return_v6.MANIFEST.json" \
  2 818da026b9a9e0ed118f87afe986d22bdbd213f98ac7856db4fd50f1266fffea \
  --external "nested/batches/$BATCH/protocol_manifest.json=$EV/fold2/pmanifest.json" \
  --external "nested/batches/$BATCH/nested_score_once.jsonl=$EV/fold2/score_once.jsonl" \
  --publish || echo "  fold2 exit=$?"
echo "── canonical fold2 落位:"
ls "task5_data/nested/batches/$BATCH/fold2" | wc -l
