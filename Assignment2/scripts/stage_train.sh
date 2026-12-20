#!/bin/bash
source "$(dirname "$0")/env.sh"
LOG="logs/train_$1.log"
python src/instance/train.py --trial "$1" "${@:2}" > "$LOG" 2>&1
for k in 1 2; do
  grep -q "^DONE" "$LOG" && exit 0
  echo "[$(date '+%F %T')] attempt $k failed, resuming" >> "logs/train_$1.retry.log"
  tail -20 "$LOG" >> "logs/train_$1.retry.log"
  mv "$LOG" "logs/train_$1.fail$k.log"
  sleep 60
  python src/instance/train.py --trial "$1" "${@:2}" --resume > "$LOG" 2>&1
done
grep -q "^DONE" "$LOG"
