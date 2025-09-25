#!/bin/bash

# Plot O and O' histograms for given ids
# Usage:
#   sbatch less/plot_fine_histograms.sh <fine_dir> "<id1 id2 ...>" [out_dir] [bins] [dpi]

set -euo pipefail

FINE_DIR=${1:-"fine_scores/lima_contaminated_biden_test_llama3.1-8b-finfluence-p1.0-seed3"}
IDS_STR=${2:-"biden_000001"}
OUT_DIR=${3:-"fine_scores/lima_contaminated_biden_test_llama3.1-8b-finfluence-p1.0-seed3"}
BINS=${4:-30}
DPI=${5:-120}

python3 plot_fine_histograms.py \
  --fine_dir "$FINE_DIR" \
  --ids $IDS_STR \
  --bins "$BINS" \
  --dpi "$DPI" \
  ${OUT_DIR:+--out_dir "$OUT_DIR"}

echo "Cleaning up temporary files..."
rm -rf "$CUSTOM_TMP" || true
echo "Done. Plots saved under: ${OUT_DIR:-$FINE_DIR}"


