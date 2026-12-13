#!/bin/bash
#BSUB -q hpc
#BSUB -J final_comparison
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -W 8:00
#BSUB -o outputs/final_comparison%J.out
#BSUB -e outputs/final_comparison%J.err

cd "${LS_SUBCWD}"
source .venv/bin/activate
python -u final_comparison.py