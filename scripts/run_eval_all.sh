#!/bin/bash
# Evaluate all prediction files in pred_results/ with grounding + answering metrics.
# Usage: bash scripts/run_eval_all.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BENCHMARK_DIR="$(dirname "$SCRIPT_DIR")"
PRED_DIR="${BENCHMARK_DIR}/pred_results"
OUTPUT_DIR="${BENCHMARK_DIR}/eval_results"
EVAL_DIR="${BENCHMARK_DIR}/evaluation"

mkdir -p "$OUTPUT_DIR"

echo "============================================"
echo "  Object10k Evaluation (all models)"
echo "  Predictions: ${PRED_DIR}"
echo "  Output:      ${OUTPUT_DIR}"
echo "============================================"

for pred_file in "${PRED_DIR}"/*_predictions.json; do
    model_name=$(basename "$pred_file" | sed 's/_predictions\.json//')
    echo ""
    echo "────────────────────────────────────────────"
    echo "  Model: ${model_name}"
    echo "────────────────────────────────────────────"

    # Grounding evaluation
    echo "[${model_name}] Running grounding evaluation..."
    python "${EVAL_DIR}/evaluate_grounding.py" \
        --pred_file "$pred_file" \
        --output_dir "$OUTPUT_DIR"

    # Answering evaluation (NLG metrics, no LLM judge)
    echo "[${model_name}] Running answering evaluation..."
    python "${EVAL_DIR}/evaluate_answering.py" \
        --pred_file "$pred_file" \
        --output_dir "$OUTPUT_DIR"

done

echo ""
echo "============================================"
echo "  All evaluations complete."
echo "  Results saved to: ${OUTPUT_DIR}"
echo "============================================"
