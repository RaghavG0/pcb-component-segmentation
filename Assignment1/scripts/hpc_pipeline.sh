#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
if ! curl -s --max-time 8 -o /dev/null https://github.com; then export YOLO_OFFLINE=1 HF_HUB_OFFLINE=1; echo "offline compute node"; fi
pip freeze > logs/pip_freeze.txt
[ -f data/processed/seg/data.yaml ] || python src/prepare_data.py --workers 4

(
  for t in cls_scratch_cnn cls_mnv3s_partial cls_mnv3s_finetune cls_effb0_finetune; do
    python src/classification/train.py --trial "$t"
  done
  bash run_classification.sh
) > logs/classification_train.log 2>&1 &
CLS_PID=$!

python src/segmentation/train.py --trial seg_yolo11n_1024 --hours ${SEG_H1:-0.35} > logs/seg_yolo11n_1024.log 2>&1
python src/segmentation/train.py --trial seg_yolo11n_640  --hours ${SEG_H2:-0.15} > logs/seg_yolo11n_640.log 2>&1
python src/segmentation/train.py --trial seg_yolov8n_1024 --hours ${SEG_H3:-0.25} > logs/seg_yolov8n_1024.log 2>&1
bash run_segmentation.sh > logs/segmentation_inference.log 2>&1
wait $CLS_PID
echo PIPELINE_DONE
