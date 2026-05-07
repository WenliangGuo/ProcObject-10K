#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# Run GPT-4o-mini as LLM-as-Judge on all prediction files.
#
# Uses the updated anti-verbosity prompts from evaluation/prompts.py.
# Results are saved to eval_results/gpt_4o_mini_as_judge/
#
# Usage:
#   bash run_gpt_judge.sh                          # All pred files, defaults
#   bash run_gpt_judge.sh gpt-4o-mini 16           # Specify model & workers
#   bash run_gpt_judge.sh gpt-4o-mini 16 single pred_results/qwen3vl_4b_evidence_pred_predictions.json
#
# Requires: OPENAI_API_KEY environment variable
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(dirname "$SCRIPT_DIR")"
PRED_DIR="$BENCH_DIR/pred_results"

JUDGE_MODEL=${1:-gpt-4o-mini}
MAX_WORKERS=${2:-8}
MODE=${3:-all}          # "all" or "single"
SINGLE_FILE=${4:-""}    # only used when MODE=single

# Validate API key
if [ -z "${OPENAI_API_KEY:-}" ]; then
    echo "ERROR: OPENAI_API_KEY is not set."
    echo "  export OPENAI_API_KEY=sk-..."
    exit 1
fi

echo "============================================"
echo "GPT-4o-mini LLM-as-Judge Evaluation"
echo "  Judge model:   $JUDGE_MODEL"
echo "  Max workers:   $MAX_WORKERS"
echo "  Mode:          $MODE"
echo "  Pred dir:      $PRED_DIR"
echo "============================================"

cd "$BENCH_DIR"

if [ "$MODE" = "single" ]; then
    if [ -z "$SINGLE_FILE" ]; then
        echo "ERROR: single mode requires a prediction file path as 4th argument."
        exit 1
    fi
    echo "Evaluating single file: $SINGLE_FILE"
    python -m evaluation.llm_judge_gpt \
        --pred_file "$SINGLE_FILE" \
        --judge_model "$JUDGE_MODEL" \
        --max_workers "$MAX_WORKERS"
else
    echo "Evaluating all prediction files in: $PRED_DIR"
    python -m evaluation.llm_judge_gpt \
        --pred_dir "$PRED_DIR" \
        --judge_model "$JUDGE_MODEL" \
        --max_workers "$MAX_WORKERS"
fi

echo ""
echo "============================================"
echo "GPT-4o-mini judge evaluation complete!"
echo "============================================"
