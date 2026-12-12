#!/bin/bash
#BSUB -q gpuv100
#BSUB -J run_tabicl
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -W 1:00
#BSUB -o outputs/run_tabicl%J.out
#BSUB -e outputs/run_tabicl%J.err

cd "${LS_SUBCWD}"
source .venv/bin/activate
python -u run_tabicl.py