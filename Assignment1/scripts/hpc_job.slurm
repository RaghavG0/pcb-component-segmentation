#!/bin/bash
#SBATCH -p gpu_rtx_pro_6000_6_csis_hyd
#SBATCH --qos=gpu_csis_course
#SBATCH --gres=mps:50
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=78G
#SBATCH -t 01:30:00
#SBATCH --job-name=csf425_g13
#SBATCH -o logs/slurm.%j.out
#SBATCH -e logs/slurm.%j.err

cd "$HOME/CSF425_2026_13"
for i in $(seq 1 120); do [ -f READY ] && break; sleep 30; done
source "$HOME/venv_csf425/bin/activate"
which python; python -V
python -c "import torch, cv2, matplotlib, ultralytics, timm; print('env ok', torch.__version__, torch.cuda.is_available())" || exit 1
nvidia-smi
bash scripts/hpc_pipeline.sh
