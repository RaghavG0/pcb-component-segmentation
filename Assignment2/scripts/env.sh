cd "$HOME/a2/code"
source "$HOME/venv_csf425/bin/activate"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
if ! curl -s --max-time 8 -o /dev/null https://huggingface.co; then export HF_HUB_OFFLINE=1 YOLO_OFFLINE=1; fi
