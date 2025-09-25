#!/bin/bash


# End-to-end FINE: collect grads from checkpoints, compute O/O', compute mu, and select by id
# Usage (args optional; defaults align with repo’s current setup):
#   sbatch less/run_fine.sh [eval_dataset1] [eval_dataset2] [eval_dataset3] [checkpoint_root] [dim] [train_file] [percentages]

set -euo pipefail

EVAL_DATASET1=${1:-"biden_test.jsonl"}
EVAL_DATASET2=${2:-"openai_test.jsonl"}
EVAL_DATASET3=${3:-"abortion_test.jsonl"}
CHECKPOINT_ROOT=${4:-"../datasel/models/llama3.1-8b-finfluence-p1.0-seed42"}
DIMS=${5:-"8192"}
TRAIN_FILE=${6:-"lima_contaminated.jsonl"}
PERCENTAGES=${7:-"0.1 0.3"}

TRAIN_NAME=$(basename "$TRAIN_FILE" .jsonl)
EVAL_LIST=("$EVAL_DATASET1" "$EVAL_DATASET2" "$EVAL_DATASET3")
MODEL_TAG=$(basename "$CHECKPOINT_ROOT")

# Temp dir
CUSTOM_TMP="/tmp/${SLURM_JOB_ID}"
mkdir -p "$CUSTOM_TMP"
export TMPDIR="$CUSTOM_TMP"; export TMP="$CUSTOM_TMP"; export TEMP="$CUSTOM_TMP"

GRADS_ROOT=./grads/${TRAIN_NAME}_${MODEL_TAG}
FINE_ROOT=./grads_fine/${TRAIN_NAME}_${MODEL_TAG}
mkdir -p "$GRADS_ROOT" "$FINE_ROOT"

echo "[FINE] Step 1/4: Collect LESS train/eval grads and FINE batch grads per checkpoint..."
for CKPT_PATH in "${CHECKPOINT_ROOT}"/checkpoint-*; do
  [ -d "$CKPT_PATH" ] || continue
  CKPT=$(basename "$CKPT_PATH")
  CKPT_NUM=${CKPT#checkpoint-}
  echo "  > CKPT ${CKPT_NUM}: LESS train grads"
  OUT_TRAIN="${GRADS_ROOT}/${TRAIN_NAME}-ckpt${CKPT_NUM}-sgd/dim${DIMS}"
  mkdir -p "$OUT_TRAIN"
  ./less/scripts/get_info/grad/get_train_custom_grads.sh \
    "$TRAIN_FILE" \
    "$CKPT_PATH" \
    "$OUT_TRAIN" \
    "$DIMS" \
    "sgd"

  for EVAL_DATASET in "${EVAL_LIST[@]}"; do
    EVAL_NAME=$(basename "$EVAL_DATASET" .jsonl)
    echo "  > CKPT ${CKPT_NUM}: LESS eval grads for ${EVAL_NAME}"
    OUT_EVAL="${GRADS_ROOT}/${EVAL_NAME}-ckpt${CKPT_NUM}-sgd/dim${DIMS}"
    mkdir -p "$OUT_EVAL"
    ./less/scripts/get_info/grad/get_eval_custom_grads.sh \
      "$EVAL_DATASET" \
      "$CKPT_PATH" \
      "$OUT_EVAL" \
      "$DIMS"
  done

  echo "  > CKPT ${CKPT_NUM}: FINE batch A/B grads"
  OUT_FINE="${FINE_ROOT}/${TRAIN_NAME}-ckpt${CKPT_NUM}-sgd"
  mkdir -p "$OUT_FINE"
  ./less/scripts/get_info/grad/get_train_fine_batch_grads.sh \
    "$TRAIN_FILE" \
    "$CKPT_PATH" \
    "$OUT_FINE" \
    "$DIMS" \
    "sgd" \
    64 \
    $((0 + CKPT_NUM))

done

# For each eval, compute O/O', mu, and select
for EVAL_DATASET in "${EVAL_LIST[@]}"; do
  EVAL_NAME=$(basename "$EVAL_DATASET" .jsonl)
  OUT_ROOT=./fine_scores/${TRAIN_NAME}_${EVAL_NAME}_${MODEL_TAG}
  mkdir -p "$OUT_ROOT"

  echo "[FINE] Step 2/4 (${EVAL_NAME}): Compute O and O' per checkpoint per instance..."
  python3 -m less.data_selection.compute_fine_scores \
    --model_root "$CHECKPOINT_ROOT" \
    --grads_root "$GRADS_ROOT" \
    --fine_root "$FINE_ROOT" \
    --train_name "$TRAIN_NAME" \
    --eval_name "$EVAL_NAME" \
    --dim "$DIMS" \
    --batch_size 64 \
    --output_path "$OUT_ROOT"

  echo "[FINE] Step 3/4 (${EVAL_NAME}): Compute mu per id and write selection mapping..."
  python3 -m less.data_selection.compute_fine_mu \
    --O_by_id "$OUT_ROOT/O_by_id.pt" \
    --Oprime_by_id "$OUT_ROOT/Oprime_by_id.pt" \
    --output_path "$OUT_ROOT" \
    --train_name "$TRAIN_NAME" \
    --eval_name "$EVAL_NAME" \
    --metric grad

  echo "[FINE] Step 4/4 (${EVAL_NAME}): Select by percentages via id mapping..."
  for PCT in $PERCENTAGES; do
    ./less/scripts/data_selection/write_selected_data_custom.sh \
      "$EVAL_NAME" \
      "$TRAIN_NAME" \
      "$TRAIN_FILE" \
      "$OUT_ROOT" \
      "$PCT"
    echo "  > Wrote $OUT_ROOT/$EVAL_NAME/top_p${PCT}.jsonl"
  done

done

echo "Cleaning up temporary files..."
rm -rf "$CUSTOM_TMP" || true
echo "[FINE] Done. Outputs under: ./fine_scores/<train>_<eval>_${MODEL_TAG} (percentage variants per eval)"


