#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INPUT="${1:-}"
CKPT="${2:-$HERE/checkpoints/best_instance.ckpt}"
OUT="${3:-$HERE/results/instance}"
if [ -z "$INPUT" ] || [[ "$INPUT" == --* ]]; then
  if [ -d "$HERE/data/pcb_dslr" ]; then INPUT="$HERE/data/pcb_dslr"; else INPUT="$HERE/samples"; fi
  CKPT="$HERE/checkpoints/best_instance.ckpt"
  OUT="$HERE/results/instance"
  ARGS=("$@")
else
  ARGS=("${@:4}")
fi
PY="${PYTHON:-python}"
"$PY" "$HERE/inference_instance.py" --input "$INPUT" --ckpt "$CKPT" --out "$OUT" "${ARGS[@]}"
