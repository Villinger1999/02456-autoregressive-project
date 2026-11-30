#!/bin/bash
#BSUB -J fold_mlp
#BSUB -q gpuv100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -W 02:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/fold_mlp.out
#BSUB -e hpc/logs/fold_mlp.err

set -eu

cd "/dtu/blackhole/1d/187261/02456-autoregressive-project"
source hpc/env.sh

uv run --group eval python eval/eval.py \
    --samples results/sequences/cfg_lambda_0.0.csv \
    --reference data/train.csv \
    --out results/eval/cfg/lambda_0 \
    --fold

uv run --group eval python eval/eval.py \
    --samples results/sequences/cfg_lambda_0.5.csv \
    --reference data/train.csv \
    --out results/eval/cfg/lambda_05 \
    --fold

uv run --group eval python eval/eval.py \
    --samples results/sequences/cfg_lambda_1.0.csv \
    --reference data/train.csv \
    --out results/eval/cfg/lambda_1 \
    --fold

uv run --group eval python eval/eval.py \
    --samples results/sequences/cfg_lambda_2.0.csv \
    --reference data/train.csv \
    --out results/eval/cfg/lambda_2 \
    --fold

uv run --group eval python eval/eval.py \
    --samples results/sequences/cfg_lambda_5.0.csv \
    --reference data/train.csv \
    --out results/eval/cfg/lambda_5 \
    --fold

uv run --group eval python eval/eval.py \
    --samples results/sequences/cg_lambda_0.0.csv \
    --reference data/train.csv \
    --out results/eval/cg/lambda_0 \
    --fold

uv run --group eval python eval/eval.py \
    --samples results/sequences/cg_lambda_0.5.csv \
    --reference data/train.csv \
    --out results/eval/cg/lambda_05 \
    --fold

uv run --group eval python eval/eval.py \
    --samples results/sequences/cg_lambda_1.0.csv \
    --reference data/train.csv \
    --out results/eval/cg/lambda_1 \
    --fold

uv run --group eval python eval/eval.py \
    --samples results/sequences/cg_lambda_2.0.csv \
    --reference data/train.csv \
    --out results/eval/cg/lambda_2 \
    --fold


uv run --group eval python eval/eval.py \
    --samples results/sequences/cg_lambda_5.0.csv \
    --reference data/train.csv \
    --out results/eval/cg/lambda_5 \
    --fold

uv run --group eval python eval/eval.py \
    --samples results/sequences/rnn_generated.csv \
    --reference data/train.csv \
    --out results/eval/rnn \
    --fold