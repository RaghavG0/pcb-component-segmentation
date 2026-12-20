#!/bin/bash
#SBATCH -p gpu_rtx_pro_6000_6_csis_hyd
#SBATCH --qos=gpu_csis_course
#SBATCH --gres=mps:50
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=78G
#SBATCH -t 03:00:00
#SBATCH --job-name=a2_tref
#SBATCH -o logs/teacher_ref.%j.out

source "$HOME/a2/code/scripts/env.sh"
rm -rf data/teacher_ref_old && mv data/teacher_ref data/teacher_ref_old
python src/teacher/pseudo_label.py > logs/teacher_pseudo_rerun.log 2>&1 || exit 1
for t in m2f_vanilla m2f_qsel m2f_pcb; do
  TS=$(python -c "import json; print(json.load(open('runs/$t/best_semantic_eval.json'))['semantic']['tau'])")
  TI=$(python -c "import json; print(json.load(open('runs/$t/best_instance_eval.json'))['instance']['tau'])")
  python src/instance/score_pseudo.py --name $t --pred-sem runs/$t/dslr_sem --pred-inst runs/$t/dslr_inst --tau-sem $TS --tau-inst $TI --out runs/pseudo/$t.json
done
TS=$(python -c "import json; print(json.load(open('runs/a1_yolo11n/val_eval.json'))['semantic']['tau'])")
TI=$(python -c "import json; print(json.load(open('runs/a1_yolo11n/val_eval.json'))['instance']['tau'])")
python src/instance/score_pseudo.py --name a1_yolo11n --pred-sem runs/a1_yolo11n/dslr --pred-inst runs/a1_yolo11n/dslr --tau-sem $TS --tau-inst $TI --out runs/pseudo/a1_yolo11n.json
python scripts/make_plots.py
echo TREF_DONE
