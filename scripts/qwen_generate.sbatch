#!/bin/bash
# Poems from a large pretrained model (llm/generate.py): same seeds and heads as our own models.
#   sbatch --export=ALL,ARGS="--name qwen7b-before --smoke" scripts/qwen_generate.sbatch     # 10 + 10 poems, ~10 min
#   sbatch --export=ALL,ARGS="--name qwen7b-before" scripts/qwen_generate.sbatch             # 500 + 150 poems
# Log: logs/<jobid>.out
#SBATCH --job-name=qwen-gen
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:v100-sxm2:1           # 32 GB: a 7B model in fp16 needs ~15 GB + cache (a 16 GB T4 is too small)
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%j.out

set -euo pipefail
module load python/3.13.5
cd ~/gushici-gpt
nvidia-smi --query-gpu=name,memory.total --format=csv
.venv/bin/python -u -W ignore -m llm.generate --model /scratch/$USER/models/${MODEL:-Qwen2.5-7B} ${ARGS}
