#!/bin/bash
#SBATCH -p gpu_rtx_pro_6000_6_csis_hyd
#SBATCH --qos=gpu_csis_course
#SBATCH --gres=mps:12
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=24G
#SBATCH -t 03:00:00
#SBATCH --job-name=a2_held
#SBATCH -o logs/heldout.%j.out

source "$HOME/a2/code/scripts/env.sh"
python -c "import torch; print('cuda', torch.cuda.is_available())" || exit 1
python scripts/eval_source_heldout.py --models m2f_pcb --out results/heldout_m2f_pcb.json > logs/eval_heldout_pcb.log 2>&1
python scripts/eval_source_heldout.py --models m2f_pcb --sets test_clean --tta --out results/heldout_m2f_pcb_tta.json > logs/eval_heldout_pcb_tta.log 2>&1
tail -n 3 logs/eval_heldout_pcb.log logs/eval_heldout_pcb_tta.log
