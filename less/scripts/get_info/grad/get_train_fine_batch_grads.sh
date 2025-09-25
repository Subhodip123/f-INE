#!/bin/bash

# Script to collect FINE batch gradients (two independent projected batch sums) per checkpoint
# Usage: ./get_train_fine_batch_grads.sh <train_file> <model_path> <output_path> <dims> <gradient_type> <batch_size> <seed>

train_file=$1 # path to training data file (e.g., tulu3_sft_mixture.jsonl)
model=$2      # path to warmup model (checkpoint-*)
output_path=$3
dims=$4       # e.g., "8192"
gradient_type=${5:-sgd} # sgd | sign
batch_size=${6:-64}
seed=${7:-0}

if [[ ! -d $output_path ]]; then
    mkdir -p $output_path
fi

echo "Collecting FINE batch gradients (A & B)"
echo "Train file: $train_file"
echo "Model: $model"
echo "Output path: $output_path"
echo "Projection dimensions: $dims"
echo "Gradient type: $gradient_type"
echo "Batch size: $batch_size"
echo "Seed: $seed"

python3 -m less.data_selection.get_info \
    --train_file "$train_file" \
    --info_type fine_batch_grads \
    --model_path "$model" \
    --output_path "$output_path" \
    --gradient_projection_dimension $dims \
    --gradient_type "$gradient_type" \
    --batch_size $batch_size \
    --seed $seed \
    --max_length 1024 \
    --use_chat_format True \
    --chat_format tulu

exit $?


