#!/bin/bash
# LoRA fine-tune of a large pretrained model (llm/lora.py), then its "after" poems (llm/generate.py --adapter).
#   sbatch -J q7b-poems --export=ALL,NAME=q7b-poems scripts/qwen_lora.sbatch
#   sbatch -J q7b-prose-poems --export=ALL,NAME=q7b-prose-poems,ARGS="--prose-chars 5000000" scripts/qwen_lora.sbatch
#   smoke: --export=ALL,NAME=q7b-smoke,ARGS="--max-steps 30",GEN="--smoke"
# Log: logs/<jobid>.out
#SBATCH --job-name=qwen-lora
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100-sxm2:1           # 32 GB: fp16 7B base (~15 GB) + adapters + activations
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%j.out

set -euo pipefail
module load python/3.13.5
cd ~/gushici-gpt
MODEL_DIR=/scratch/$USER/models/${MODEL:-Qwen2.5-7B}
nvidia-smi --query-gpu=name,memory.total --format=csv
.venv/bin/python -u -W ignore -m llm.lora --model "$MODEL_DIR" --name "$NAME" ${ARGS:-}
.venv/bin/python -u -W ignore -m llm.generate --model "$MODEL_DIR" --adapter "llm/out/$NAME/adapter" --name "$NAME" ${GEN:-}
