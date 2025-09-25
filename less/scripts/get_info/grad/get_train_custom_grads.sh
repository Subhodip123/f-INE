#!/bin/bash

# Script to collect gradients from custom training data (like tulu3_sft_mixture.jsonl)
# Usage: ./get_train_custom_grads.sh <train_file> <model_path> <output_path> <dims> <gradient_type>

train_file=$1 # path to training data file (e.g., tulu3_sft_mixture.jsonl)
model=$2 # path to warmup model
output_path=$3 # path to output directory
dims=$4 # dimension of projection, can be a list (e.g., "8192")
gradient_type=$5 # gradient type: adam, sgd, or sign

if [[ ! -d $output_path ]]; then
    mkdir -p $output_path
fi

echo "Collecting gradients from training data: $train_file"
echo "Model: $model"
echo "Output path: $output_path"
echo "Projection dimensions: $dims"
echo "Gradient type: $gradient_type"

python3 -m less.data_selection.get_info \
--train_file "$train_file" \
--info_type grads \
--model_path "$model" \
--output_path "$output_path" \
--gradient_projection_dimension $dims \
--gradient_type "$gradient_type" \
--max_length 1024 \
--use_chat_format True \
--chat_format tulu
