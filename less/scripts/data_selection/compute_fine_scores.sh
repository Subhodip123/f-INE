#!/bin/bash

# Compute FINE O and O' per checkpoint per instance
# Usage (all args optional; sensible defaults from fine_pipeline are used):
#   ./compute_fine_scores.sh [model_root] [grads_root] [fine_root] [train_name] [eval_name] [dim] [batch_size] [output_path]

set -euo pipefail

MODEL_ROOT=${1:-"../datasel/models/llama3.1-8b-finfluence-p1.0-seed42"}
GRADS_ROOT=${2:-"./grads/lima_biden_llama3.1-8b"}
FINE_ROOT=${3:-"./grads_fine/lima_biden_llama3.1-8b"}
TRAIN_NAME=${4:-"lima_biden"}
EVAL_NAME=${5:-"biden_test"}
DIM=${6:-8192}
BATCH_SIZE=${7:-64}
OUTPUT_PATH=${8:-"./fine_scores/${TRAIN_NAME}_${EVAL_NAME}"}

mkdir -p "$OUTPUT_PATH"

python3 -m less.data_selection.compute_fine_scores \
  --model_root "$MODEL_ROOT" \
  --grads_root "$GRADS_ROOT" \
  --fine_root "$FINE_ROOT" \
  --train_name "$TRAIN_NAME" \
  --eval_name "$EVAL_NAME" \
  --dim "$DIM" \
  --batch_size "$BATCH_SIZE" \
  --output_path "$OUTPUT_PATH"


