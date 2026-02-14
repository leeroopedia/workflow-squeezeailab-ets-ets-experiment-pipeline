#!/usr/bin/env bash
#
# Launch policy and reward model servers for ETS tree search.
#
# Usage:
#   bash scripts/launch_servers.sh <policy_model_path> <reward_model_path>
#
# The policy model server runs on GPU 0, port 30000.
# The reward model server runs on GPU 1, port 30020.
#
# Requirements:
#   - sglang-ets installed (see README)
#   - At least 2 GPUs available
#
# Both servers run in the background. Check logs with:
#   tail -f policy_server.log
#   tail -f reward_server.log

set -e

POLICY_MODEL="${1:?Usage: $0 <policy_model_path> <reward_model_path>}"
REWARD_MODEL="${2:?Usage: $0 <policy_model_path> <reward_model_path>}"

POLICY_PORT="${POLICY_PORT:-30000}"
REWARD_PORT="${REWARD_PORT:-30020}"
POLICY_GPU="${POLICY_GPU:-0}"
REWARD_GPU="${REWARD_GPU:-1}"
TP_SIZE="${TP_SIZE:-1}"

echo "Starting policy model server..."
echo "  Model: ${POLICY_MODEL}"
echo "  Port:  ${POLICY_PORT}"
echo "  GPU:   ${POLICY_GPU}"
CUDA_VISIBLE_DEVICES=${POLICY_GPU} python3 -m sglang.launch_server \
    --model-path "${POLICY_MODEL}" \
    --port "${POLICY_PORT}" \
    --tp-size "${TP_SIZE}" \
    --trust-remote-code \
    > policy_server.log 2>&1 &
POLICY_PID=$!
echo "  PID:   ${POLICY_PID}"

echo "Starting reward model server..."
echo "  Model: ${REWARD_MODEL}"
echo "  Port:  ${REWARD_PORT}"
echo "  GPU:   ${REWARD_GPU}"
CUDA_VISIBLE_DEVICES=${REWARD_GPU} python3 -m sglang.launch_server \
    --model-path "${REWARD_MODEL}" \
    --port "${REWARD_PORT}" \
    --tp-size "${TP_SIZE}" \
    --trust-remote-code \
    --mem-fraction-static 0.85 \
    > reward_server.log 2>&1 &
REWARD_PID=$!
echo "  PID:   ${REWARD_PID}"

echo ""
echo "Servers starting in background."
echo "  Policy server log: policy_server.log (PID: ${POLICY_PID})"
echo "  Reward server log: reward_server.log (PID: ${REWARD_PID})"
echo ""
echo "Wait for servers to be ready before running tree search."
echo "Check readiness with:"
echo "  curl http://localhost:${POLICY_PORT}/get_model_info"
echo "  curl http://localhost:${REWARD_PORT}/get_model_info"
