#!/bin/bash
#SBATCH -p gpu_rtx_pro_6000_6_csis_hyd
#SBATCH --qos=gpu_csis_course
#SBATCH --gres=mps:50
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=78G
#SBATCH -t 2-00:00:00
#SBATCH --job-name=a2_main
#SBATCH -o logs/main.%j.out

source "$HOME/a2/code/scripts/env.sh"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch, timm, ultralytics; print('env ok', torch.__version__, torch.cuda.is_available())" || exit 1
pip freeze > logs/pip_freeze.txt
bash scripts/pipeline.sh
