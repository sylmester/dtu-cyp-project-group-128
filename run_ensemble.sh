#!/bin/bash
#BSUB -q gpuv100
#BSUB -J run_ensemble
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 04:00
#BSUB -o outputs/run_ensemble_%J.out
#BSUB -e outputs/run_ensemble_%J.err

cd "${LS_SUBCWD}"
source .venv/bin/activate
python -u run_ensemble.py