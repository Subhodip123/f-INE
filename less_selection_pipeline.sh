#!/bin/bash


# Master SLURM pipeline for LESS matching + selection (id-aware when available)
# Usage (all args optional; sensible defaults align with fine_pipeline):
#   sbatch less_selection_pipeline.sh [grads_root] [train_name] [eval_name1] [eval_name2] [eval_name3] [train_files] [output_path] [dim] [percentages] [ckpts] [checkpoint_root]

set -euo pipefail

GRADS_ROOT=${1:-"./grads/lima_biden_llama3.1-8b"}
TRAIN_NAME=${2:-"lima_biden"}
EVAL_NAME1=${3:-"biden_test"}
EVAL_NAME2=${4:-"openai_test"}
EVAL_NAME3=${5:-"abortion_test"}
TRAIN_FILES=${6:-"lima_contaminated.jsonl"}
OUTPUT_PATH_BASE=${7:-"./selected_data"}
DIM=${8:-8192}
PERCENTAGES=${9:-"0.1 0.3"}
CKPTS=${10:-}
CHECKPOINT_ROOT=${11:-}

# Namespace output path by model root basename if provided
if [ -n "$CHECKPOINT_ROOT" ]; then
  MODEL_TAG=$(basename "$CHECKPOINT_ROOT")
  OUTPUT_PATH="${OUTPUT_PATH_BASE}_${MODEL_TAG}"
else
  OUTPUT_PATH="$OUTPUT_PATH_BASE"
fi

# Set up temporary directory using /tmp/jobid (same as less_pipeline.sh)
CUSTOM_TMP="/tmp/${SLURM_JOB_ID}"
mkdir -p "$CUSTOM_TMP"
export TMPDIR="$CUSTOM_TMP"
export TMP="$CUSTOM_TMP"
export TEMP="$CUSTOM_TMP"

for EVAL_NAME in "$EVAL_NAME1" "$EVAL_NAME2" "$EVAL_NAME3"; do
  [ -n "$EVAL_NAME" ] || continue
  ./less/scripts/data_selection/run_less_selection.sh \
    "$GRADS_ROOT" \
    "$TRAIN_NAME" \
    "$EVAL_NAME" \
    "$TRAIN_FILES" \
    "$OUTPUT_PATH" \
    "$DIM" \
    "0.1" \
    "$CKPTS"
  # If multiple percentages requested, re-run selection with different P
  for PCT in $PERCENTAGES; do
    if [ "$PCT" != "0.1" ]; then
      ./less/scripts/data_selection/write_selected_data_custom.sh \
        "$EVAL_NAME" \
        "$TRAIN_NAME" \
        "$TRAIN_FILES" \
        "$OUTPUT_PATH" \
        "$PCT"
      echo "Done $EVAL_NAME -> $OUTPUT_PATH/$EVAL_NAME/top_p${PCT}.jsonl"
    fi
  done
  echo "Done $EVAL_NAME -> $OUTPUT_PATH/$EVAL_NAME/top_p0.1.jsonl"
done

echo "Cleaning up temporary files..."
rm -rf "$CUSTOM_TMP" || true
echo "Done."


