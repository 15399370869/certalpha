#!/bin/bash
cd "/d/Quantity Finance/ai挖掘因子/wt_r20"
D="/d/Quantity Finance/ai挖掘因子/certalpha/.venv/Scripts/python.exe"
OUTBASE="D:/Quantity Finance/ai挖掘因子/task5_data/fusion/determinism_v13"
for i in 1 2 3; do
  echo "==== run$i $(date -u +%FT%TZ) ===="
  "$D" -X utf8 -u scripts/r21_det_run.py --out "$OUTBASE/run$i" || { echo "RUN$i-FAIL"; exit 1; }
done
echo ALLRUNS-DONE
