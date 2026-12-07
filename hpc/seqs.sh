#!/bin/bash
#BSUB -q gpuv100
#BSUB -J sequences
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 2:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/seqs.out
#BSUB -e hpc/logs/seqs.err

# Submit your training run to a GPU queue:   bsub < hpc/train.sh

cd "/dtu/blackhole/1d/187261/02456-autoregressive-project"
source hpc/env.sh
uv run python src/protgen/models/generate_cfg.py
uv run python src/protgen/models/generate_cg.py
uv run python src/protgen/models/generate_rnn.py