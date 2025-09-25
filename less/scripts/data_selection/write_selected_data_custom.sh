#!/bin/bash

# Custom script to select top-k influential data points using influence mapping
# Usage: ./write_selected_data_custom.sh <target_task_names> <train_file_names> <train_files> <output_path> <percentage>

target_task_names=$1 # target task names (e.g., "vaccine_mmlu")
train_file_names=$2 # training file names (e.g., "tulu3_sft_mixture")
train_files=$3 # path to training files (e.g., "data/training_data/tulu3_sft_mixture.jsonl")
output_path=$4 # output directory
percentage=$5 # percentage of data to select

echo "Selecting top-k influential data points using influence mapping..."
echo "Target task names: $target_task_names"
echo "Train file names: $train_file_names"
echo "Train files: $train_files"
echo "Output path: $output_path"
echo "Percentage: $percentage"

# Run the command
python3 -m less.data_selection.write_selected_data_custom \
--target_task_names "$target_task_names" \
--train_file_names "$train_file_names" \
--train_files "$train_files" \
--output_path "$output_path" \
--percentage "$percentage"
