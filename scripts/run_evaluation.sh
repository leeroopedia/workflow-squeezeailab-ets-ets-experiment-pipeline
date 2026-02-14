#!/usr/bin/env bash
#
# Evaluate ETS tree search results across all search widths.
#
# Usage:
#   bash scripts/run_evaluation.sh
#
# Runs weighted majority voting with last-step aggregation
# for each width in {16, 64, 256}.

set -e

for WIDTH in 16 64 256; do
    RESULTS_PATH="exp_results/ets_${WIDTH}_math500/answers.json"
    OUTPUT_PATH="exp_results/ets_${WIDTH}_math500/results_vote_last.txt"

    if [ ! -f "${RESULTS_PATH}" ]; then
        echo "Skipping width=${WIDTH}: ${RESULTS_PATH} not found"
        continue
    fi

    echo "Evaluating width=${WIDTH}..."
    python3 scripts/evaluate.py \
        --path "${RESULTS_PATH}" \
        --agg_func majority_vote \
        --output_path "${OUTPUT_PATH}" \
        --model_type llemma \
        --weighted \
        --weight_agg last
done

echo "Evaluation complete."
