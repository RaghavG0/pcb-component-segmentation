#!/bin/bash
source "$(dirname "$0")/env.sh"
FINAL=$(python scripts/select_final.py)
echo "final trial: $FINAL"
echo "$FINAL" > runs/final_trial.txt
for t in m2f_vanilla m2f_qsel m2f_pcb; do
  [ -f runs/$t/best_instance.pt ] || continue
  python scripts/export_checkpoint.py --run $t --task semantic --out runs/$t/export/best_semantic.ckpt
  python scripts/export_checkpoint.py --run $t --task instance --out runs/$t/export/best_instance.ckpt
done
cp runs/$FINAL/export/best_semantic.ckpt checkpoints/best_semantic.ckpt
cp runs/$FINAL/export/best_instance.ckpt checkpoints/best_instance.ckpt
python src/semantic/eval_semantic.py --run "$FINAL" > logs/eval_semantic.log 2>&1
python scripts/benchmark.py
BOARDS=$(python -c "import sys; sys.path.insert(0,'src/common'); from subset import public_subset; print(','.join(b for b,_ in public_subset('data/pcb_dslr')))")
python inference_semantic.py --input data/pcb_dslr --boards "$BOARDS" --out results/semantic --gradcam --cam-class R,C,U,J --save-conf
python inference_instance.py --input data/pcb_dslr --boards "$BOARDS" --out results/instance --gradcam
for t in m2f_vanilla m2f_qsel m2f_pcb; do
  [ -f runs/$t/export/best_instance.ckpt ] || continue
  python inference_semantic.py --input data/pcb_dslr --boards "$BOARDS" --ckpt runs/$t/export/best_semantic.ckpt --out runs/$t/dslr_sem --save-conf --vis-max-side 800
  python inference_instance.py --input data/pcb_dslr --boards "$BOARDS" --ckpt runs/$t/export/best_instance.ckpt --out runs/$t/dslr_inst --conf 0.05 --vis-max-side 800
done
if [ -d data/teacher_ref ]; then
  mkdir -p runs/pseudo
  for t in m2f_vanilla m2f_qsel m2f_pcb; do
    [ -d runs/$t/dslr_inst ] || continue
    TS=$(python -c "import json; print(json.load(open('runs/$t/best_semantic_eval.json'))['semantic']['tau'])")
    TI=$(python -c "import json; print(json.load(open('runs/$t/best_instance_eval.json'))['instance']['tau'])")
    python src/instance/score_pseudo.py --name $t --pred-sem runs/$t/dslr_sem --pred-inst runs/$t/dslr_inst --tau-sem $TS --tau-inst $TI --out runs/pseudo/$t.json
  done
  if [ -f runs/a1_yolo11n/val_eval.json ]; then
    TS=$(python -c "import json; print(json.load(open('runs/a1_yolo11n/val_eval.json'))['semantic']['tau'])")
    TI=$(python -c "import json; print(json.load(open('runs/a1_yolo11n/val_eval.json'))['instance']['tau'])")
    python src/instance/score_pseudo.py --name a1_yolo11n --pred-sem runs/a1_yolo11n/dslr --pred-inst runs/a1_yolo11n/dslr --tau-sem $TS --tau-inst $TI --out runs/pseudo/a1_yolo11n.json
  fi
fi
python scripts/make_plots.py
python scripts/make_qualitative.py
python scripts/make_stats.py
