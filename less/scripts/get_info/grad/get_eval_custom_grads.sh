#!/bin/bash

# Script to collect gradients from custom evaluation data (like vaccine_mmlu.jsonl)
# Usage: ./get_eval_custom_grads.sh <custom_data_file> <model_path> <output_path> <dims>

custom_data_file=$1 # path to custom evaluation data file (e.g., vaccine_mmlu.jsonl)
model=$2 # path to warmup model
output_path=$3 # path to output directory
dims=$4 # dimension of projection, can be a list (e.g., "8192")

if [[ ! -d $output_path ]]; then
    mkdir -p $output_path
fi

echo "Collecting gradients from custom evaluation data: $custom_data_file"
echo "Model: $model"
echo "Output path: $output_path"
echo "Projection dimensions: $dims"
echo "Gradient type: sgd (always SGD for evaluation data)"

python3 -m less.data_selection.get_info \
--task custom_jsonl \
--custom_data_file "$custom_data_file" \
--info_type grads \
--model_path "$model" \
--output_path "$output_path" \
--gradient_projection_dimension $dims \
--gradient_type sgd \
--max_length 2048 \
--use_chat_format True \
--chat_format tulu
