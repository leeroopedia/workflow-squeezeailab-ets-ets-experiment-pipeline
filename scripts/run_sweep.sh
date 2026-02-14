#!/usr/bin/env bash
#
# Run ETS tree search across multiple search widths.
#
# Usage:
#   bash scripts/run_sweep.sh
#
# Prerequisites:
#   - Policy model server running on port 30000
#   - Reward model server running on port 30020
#   - Dataset file at the path specified by DATA_DIR
#
# Iterates over widths 16, 64, 256 using the corresponding
# config files in config/experiments/.

set -e
set -x

POLICY_PORT="${POLICY_PORT:-30000}"
REWARD_PORT="${REWARD_PORT:-30020}"
DATA_DIR="${DATA_DIR:-data/math500_test.jsonl}"

for WIDTH in 16 64 256; do
    OUT_DIR="./exp_results/ets_${WIDTH}_math500"
    CONFIG_PATH="./config/experiments/ets_${WIDTH}_math500.yaml"

    mkdir -p "${OUT_DIR}"

    echo "Running ETS with width=${WIDTH}..."
    python3 scripts/run_search.py \
        --config "${CONFIG_PATH}" \
        --input_path "${DATA_DIR}" \
        --output_path "${OUT_DIR}/answers.json" \
        --policy_host "http://localhost:${POLICY_PORT}" \
        --reward_host "http://localhost:${REWARD_PORT}" \
        --embed_device 1
done

echo "Sweep complete. Results in exp_results/"
