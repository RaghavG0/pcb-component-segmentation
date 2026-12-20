#!/bin/bash
#SBATCH -p gpu_rtx_pro_6000_6_csis_hyd
#SBATCH --qos=gpu_csis_course
#SBATCH --gres=mps:50
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=78G
#SBATCH -t 00:55:00
#SBATCH --job-name=csf425_g13_seglong
#SBATCH -o logs/slurm.%j.out
#SBATCH -e logs/slurm.%j.err

cd "$HOME/CSF425_2026_13"
source "$HOME/venv_csf425/bin/activate"
python -c "import torch, ultralytics; print('env ok', torch.cuda.is_available())" || exit 1
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
python src/segmentation/train.py --trial seg_yolo11n_1024_long --hours ${SEG_LONG_H:-0.6} > logs/seg_yolo11n_1024_long.log 2>&1
bash run_segmentation.sh > logs/segmentation_inference_long.log 2>&1
echo SEG_LONG_DONE
