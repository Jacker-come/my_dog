#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" OMP_NUM_THREADS=2
base="${BASE_CKPT:-logs/m3/precision/2026-12-22_14-15-54_m3_v24_balance/model_2400.pt}"
exec ../unitree_rl_mjlab/.venv/bin/python -u -m common.cli.train M3-Precision --m3-v25 \
  --env.scene.num-envs "${1:-4096}" --agent.max-iterations "${2:-3000}" \
  --agent.initial-actor "$base" --agent.algorithm.learning-rate 0.00001 \
  --agent.save-interval 500 --agent.run-name "${3:-m3_v25_ppo}"
