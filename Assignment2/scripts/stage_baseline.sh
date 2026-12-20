#!/bin/bash
source "$(dirname "$0")/env.sh"
python src/baseline/a1_baseline.py "$@" > logs/a1_baseline.log 2>&1 || { sleep 60; python src/baseline/a1_baseline.py "$@" > logs/a1_baseline.retry.log 2>&1; }
