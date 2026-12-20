#!/bin/bash
source "$(dirname "$0")/env.sh"
python src/teacher/train_teacher.py "$@" > logs/teacher_train.log 2>&1 || { sleep 60; python src/teacher/train_teacher.py "$@" > logs/teacher_train.retry.log 2>&1; }
python src/teacher/pseudo_label.py > logs/teacher_pseudo.log 2>&1 || { sleep 60; python src/teacher/pseudo_label.py > logs/teacher_pseudo.retry.log 2>&1; }
