#!/bin/bash

# Optimized version of matching_custom.sh with OOM prevention through chunking
# Usage: ./matching_custom_opt.sh <gradient_path> <train_file_names> <ckpts> <checkpoint_weights> <validation_gradient_path> <target_task_names> <output_path> [chunk_size]

set -e

# Parse arguments
GRADIENT_PATH=$1
TRAIN_FILE_NAMES=$2
CKPTS=$3
CHECKPOINT_WEIGHTS=$4
VALIDATION_GRADIENT_PATH=$5
TARGET_TASK_NAMES=$6
OUTPUT_PATH=$7
CHUNK_SIZE=${8:-10000}  # Default chunk size for OOM prevention

echo "Running optimized matching_custom.py with chunking..."
echo "Gradient path: $GRADIENT_PATH"
echo "Train file names: $TRAIN_FILE_NAMES"
echo "Checkpoints: $CKPTS"
echo "Checkpoint weights: $CHECKPOINT_WEIGHTS"
echo "Validation gradient path: $VALIDATION_GRADIENT_PATH"
echo "Target task names: $TARGET_TASK_NAMES"
echo "Output path: $OUTPUT_PATH"
echo "Chunk size: $CHUNK_SIZE"

# Run the optimized Python script
python3 -m less.data_selection.matching_custom_opt \
    --gradient_path "$GRADIENT_PATH" \
    --train_file_names $TRAIN_FILE_NAMES \
    --ckpts $CKPTS \
    --checkpoint_weights $CHECKPOINT_WEIGHTS \
    --validation_gradient_path "$VALIDATION_GRADIENT_PATH" \
    --target_task_names $TARGET_TASK_NAMES \
    --output_path "$OUTPUT_PATH" \
    --chunk_size $CHUNK_SIZE

echo "Optimized matching completed!"
