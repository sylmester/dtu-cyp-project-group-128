#!/bin/bash
#BSUB -q gpuv100
#BSUB -J tabicl
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -W 1:00
#BSUB -o outputs/tabicl_%J.out
#BSUB -e outputs/tabicl_%J.err

cd "${LS_SUBCWD}"
source .venv/bin/activate
python -u mol_jepa_create_embeddings.py