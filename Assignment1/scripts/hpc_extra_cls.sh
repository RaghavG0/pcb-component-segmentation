#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
source "$HOME/venv_csf425/bin/activate"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
while pgrep -u "$USER" -f "classification/train.py|inference_classification" >/dev/null; do sleep 10; done
for t in cls_mnv3s_strong128 cls_effb0_strong128 cls_scratch_strong; do
  python src/classification/train.py --trial "$t"
done
best=$(python -c "import json;s=json.load(open('results/classification/classification_stats.json'));print(max(s,key=lambda e:e['val_metrics']['S_cls'])['config_name'])")
for seed in 1 2; do python src/classification/train.py --trial "$best" --seed "$seed"; done
bash run_classification.sh
echo EXTRA_CLS_DONE
