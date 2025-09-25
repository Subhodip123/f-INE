#!/bin/bash

# Custom matching script for LESS data selection
# Usage: ./matching_custom.sh <gradient_path> <train_file_names> <ckpts> <checkpoint_weights> <validation_gradient_path> <target_task_names> <output_path>

gradient_path=$1 # path template for training gradients (e.g., "../grads/llama3.1-8b-warmup/{}-ckpt{}-adam/dim8192")
train_file_names=$2 # training file names (e.g., "tulu3_sft_mixture")
ckpts=$3 # checkpoint numbers (e.g., "105 211 317")
checkpoint_weights=$4 # checkpoint weights (e.g., "1.6877e-05 1.2859e-05 7.7030e-06")

validation_gradient_path=$5 # path template for validation gradients (e.g., "../grads/llama3.1-8b-warmup/{}-ckpt{}-sgd/dim8192")
target_task_names=$6 # target task names (e.g., "vaccine_mmlu")
output_path=$7 # output directory

if [[ ! -d $output_path ]]; then
    mkdir -p $output_path
fi

echo "Running LESS matching for custom task..."
echo "Training gradient path: $gradient_path"
echo "Train file names: $train_file_names"
echo "Checkpoints: $ckpts"
echo "Checkpoint weights: $checkpoint_weights"
echo "Validation gradient path: $validation_gradient_path"
echo "Target task names: $target_task_names"
echo "Output path: $output_path"

python3 -m less.data_selection.matching_custom \
--gradient_path "$gradient_path" \
--train_file_names $train_file_names \
--ckpts $ckpts \
--checkpoint_weights $checkpoint_weights \
--validation_gradient_path "$validation_gradient_path" \
--target_task_names $target_task_names \
--output_path "$output_path"
