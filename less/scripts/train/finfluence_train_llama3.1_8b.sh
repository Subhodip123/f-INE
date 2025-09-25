#!/bin/bash

# f-Influence Training Script for Llama 3.1 8B
# Saves 100 LoRA checkpoints with Adam optimizer state over 15 epochs for f-Influence gradient collection
# Usage: sbatch finfluence_train_llama3.1_8b.sh [percentage] [data_seed] [job_name]
unset PYTORCH_CUDA_ALLOC_CONF

# Default parameters
PERCENTAGE=${1:-1.0} # Use full dataset for f-influence
DATA_SEED=${2:-42}
JOB_NAME=${3:-"llama3.1-8b-finfluence-p${PERCENTAGE}-seed${DATA_SEED}"}

# Model and data paths
MODEL_PATH="meta-llama/Llama-3.1-8B"
TRAIN_FILE="../datasel/data/training_data/lima_contaminated.jsonl"  # Your contaminated data
OUTPUT_DIR="../datasel/models/${JOB_NAME}"

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo "=========================================="
echo "Llama 3.1 8B f-Influence Training"
echo "=========================================="
echo "Model: $MODEL_PATH"
echo "Training data: $TRAIN_FILE"
echo "Percentage: $PERCENTAGE"
echo "Data seed: $DATA_SEED"
echo "Output directory: $OUTPUT_DIR"
echo "Job name: $JOB_NAME"
echo "=========================================="

# Calculate save interval for 100 timesteps over 15 epochs
# Assuming  samples in Alpaca dataset
TOTAL_SAMPLES=1053
EFFECTIVE_BATCH_SIZE=64  # per_device_train_batch_size * gradient_accumulation_steps
STEPS_PER_EPOCH=$((TOTAL_SAMPLES / EFFECTIVE_BATCH_SIZE))
TOTAL_STEPS_FOR_15_EPOCHS=$((STEPS_PER_EPOCH * 15))
SAVE_INTERVAL=$((TOTAL_STEPS_FOR_15_EPOCHS / 100))

echo "Training configuration:"
echo "  Total samples: $TOTAL_SAMPLES"
echo "  Effective batch size: $EFFECTIVE_BATCH_SIZE"
echo "  Steps per epoch: $STEPS_PER_EPOCH"
echo "  Total steps for 15 epochs: $TOTAL_STEPS_FOR_15_EPOCHS"
echo "  Save interval: $SAVE_INTERVAL (every $SAVE_INTERVAL steps)"
echo "  Expected checkpoints: $((TOTAL_STEPS_FOR_15_EPOCHS / SAVE_INTERVAL))"
echo "=========================================="

# Set up training arguments
ID=$RANDOM
export header="torchrun --nproc_per_node 1 --nnodes 1 \
--rdzv-id=$ID --rdzv_backend c10d \
-m less.train.train"

export training_args="--do_train True \
--model_name_or_path $MODEL_PATH \
--output_dir $OUTPUT_DIR \
--train_files $TRAIN_FILE \
--max_seq_length 1024 \
--use_fast_tokenizer True \
--lr_scheduler_type linear \
--warmup_ratio 0.03 \
--weight_decay 0.0 \
--evaluation_strategy no \
--logging_steps 10 \
--save_strategy steps \
--save_steps $SAVE_INTERVAL \
--num_train_epochs 15 \
--bf16 True \
--tf32 False \
--fp16 False \
--overwrite_output_dir True \
--report_to none \
--optim adamw_torch \
--seed $DATA_SEED \
--percentage $PERCENTAGE \
--lora True \
--lora_r 32 \
--lora_alpha 64 \
--lora_dropout 0.1 \
--lora_target_modules q_proj k_proj v_proj o_proj \
--learning_rate 2e-05 \
--per_device_train_batch_size 1 \
--gradient_accumulation_steps 64 \
--dataloader_num_workers 4 \
--remove_unused_columns False \
--gradient_checkpointing True"

echo "Starting f-Influence training..."
echo "Command: $header $training_args"

# Run training
eval "$header" "$training_args" 2>&1 | tee "$OUTPUT_DIR/train.log"

if [ $? -eq 0 ]; then
    echo "=========================================="
    echo "Training completed successfully!"
    echo "=========================================="
    echo "Model saved to: $OUTPUT_DIR"
    echo "Training log: $OUTPUT_DIR/train.log"
    echo ""
    echo "Available checkpoints:"
    ls -la "$OUTPUT_DIR"/checkpoint-* 2>/dev/null || echo "No checkpoints found"
    echo ""
    echo "Checkpoint numbers for gradient collection:"
    for i in {0..99}; do
        checkpoint_num=$((i * SAVE_INTERVAL))
        if [ -d "$OUTPUT_DIR/checkpoint-$checkpoint_num" ]; then
            echo "  checkpoint-$checkpoint_num"
        fi
    done
    echo ""
    echo "To collect gradients for f-Influence:"
    echo "sbatch run_finfluence_gradient_collection.sh $OUTPUT_DIR"
    echo "=========================================="
else
    echo "=========================================="
    echo "Training failed!"
    echo "=========================================="
    echo "Check the log file: $OUTPUT_DIR/train.log"
    exit 1
fi
