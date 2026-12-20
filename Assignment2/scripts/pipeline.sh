#!/bin/bash
source "$(dirname "$0")/env.sh"
stage() { echo "[$(date '+%F %T')] START $1"; shift; "$@"; echo "[$(date '+%F %T')] END rc=$?"; }

[ -f data/tiles/meta.json ] || stage prepare bash scripts/stage_prepare.sh > logs/prepare.log 2>&1
[ -f data/tiles/meta.json ] || { sleep 60; stage prepare_retry bash scripts/stage_prepare.sh > logs/prepare.retry.log 2>&1; }
stage smoke python src/instance/train.py --trial m2f_pcb --iters 100 --val-limit 8 --seed 999 > logs/smoke.log 2>&1
grep -q "^DONE" logs/smoke.log || { sleep 60; stage smoke_retry python src/instance/train.py --trial m2f_pcb --iters 100 --val-limit 8 --seed 999 > logs/smoke.log 2>&1; }
if ! grep -q "^DONE" logs/smoke.log; then echo "smoke test failed, see logs/smoke.log"; exit 1; fi
rm -rf runs/m2f_pcb_seed999

stage train_pcb_vanilla bash -c "bash scripts/stage_train.sh m2f_pcb --hours 9.5 & P1=\$!; sleep 120; bash scripts/stage_train.sh m2f_vanilla --hours 9 & P2=\$!; wait \$P1 \$P2"
stage train_qsel_teacher bash -c "bash scripts/stage_train.sh m2f_qsel --hours 7 & P1=\$!; sleep 60; bash scripts/stage_teacher.sh --hours 3 & P2=\$!; wait \$P1 \$P2"
stage baseline bash scripts/stage_baseline.sh
stage finalize bash scripts/stage_finalize.sh > logs/finalize.log 2>&1
echo PIPELINE_DONE
