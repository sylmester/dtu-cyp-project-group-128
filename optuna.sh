#!/bin/bash
#BSUB -q hpc
#BSUB -J optuna
#BSUB -n 1
#BSUB -R "rusage[mem=2GB]"
#BSUB -W 24:00
#BSUB -o outputs/optuna_%J.out
#BSUB -e outputs/optuna_%J.err

cd "${LS_SUBCWD}"
source .venv/bin/activate
python -u testing/optuna_simple.py