#!/bin/bash

# Optimized master script to run LESS matching and selection with OOM prevention (id-aware when available)
# Usage:
#   ./run_less_selection_opt.sh <grads_root> <train_name> <eval_name> <train_files> <output_path> [dim=8192] [percentage=0.1] [chunk_size=10000]
# Where grads are at: <grads_root>/{name}-ckpt<CKPT>-sgd/dim<DIM>/dim<DIM>/grads-*.pt

set -euo pipefail

GRADS_ROOT=$1
TRAIN_NAME=$2
EVAL_NAME=$3
TRAIN_FILES=$4
OUTPUT_PATH=$5
DIM=${6:-8192}
PERCENTAGE=${7:-0.1}
CHUNK_SIZE=${8:-10000}  # New parameter for chunking

mkdir -p "$OUTPUT_PATH/$EVAL_NAME"
echo "Running optimized LESS matching and selection for $TRAIN_NAME -> $EVAL_NAME"
echo "Using chunk size: $CHUNK_SIZE for OOM prevention"

# Auto-detect checkpoints from train grads only (validation ckpts will be skipped if missing)
TRAIN_DIR_PATTERN="${GRADS_ROOT}/${TRAIN_NAME}-ckpt*-sgd"
mapfile -t TRAIN_DIRS < <(compgen -G "$TRAIN_DIR_PATTERN" || true)
if [ ${#TRAIN_DIRS[@]} -eq 0 ]; then
  echo "Error"
  echo "ERROR: No train checkpoint dirs found under pattern: $TRAIN_DIR_PATTERN" >&2
  exit 1
fi

CKPTS=$(printf '%s\n' "${TRAIN_DIRS[@]}" | sed -E 's#.*/'"${TRAIN_NAME}"'-ckpt([0-9]+)-sgd$#\1#' | sort -n | xargs)
if [ -z "$CKPTS" ]; then
  echo "ERROR: Failed to extract checkpoint numbers from train dirs" >&2
  exit 1
fi

echo "Detected checkpoints: $CKPTS"

# Equal weights (normalized later in matching_custom_opt). Avoid pipefail issues with `yes|head`.
NUM_CKPTS=$(printf '%s\n' $CKPTS | wc -w | awk '{print $1}')
# Build a space-separated string of N ones
WEIGHTS=""
for _ in $(seq 1 "$NUM_CKPTS"); do
  WEIGHTS+="1 "
done
WEIGHTS=${WEIGHTS% }

# Template must match Python .format(ckpt, name) order used in matching_custom_opt.py
# So we use positional placeholders: {1} = name, {0} = ckpt
GRADIENT_PATH_TEMPLATE="${GRADS_ROOT}/{1}-ckpt{0}-sgd/dim${DIM}/dim${DIM}"

echo "Running optimized LESS matching with chunking..."
./less/scripts/data_selection/matching_custom_opt.sh \
  "$GRADIENT_PATH_TEMPLATE" \
  "$TRAIN_NAME" \
  "$CKPTS" \
  "$WEIGHTS" \
  "$GRADIENT_PATH_TEMPLATE" \
  "$EVAL_NAME" \
  "$OUTPUT_PATH" \
  "$CHUNK_SIZE"

echo "Selecting top by percentage: $PERCENTAGE"
./less/scripts/data_selection/write_selected_data_custom.sh \
  "$EVAL_NAME" \
  "$TRAIN_NAME" \
  "$TRAIN_FILES" \
  "$OUTPUT_PATH" \
  "$PERCENTAGE"

echo "Done. Selected data at: $OUTPUT_PATH/$EVAL_NAME/top_p${PERCENTAGE}.jsonl"
