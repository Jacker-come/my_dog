#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" OMP_NUM_THREADS=2
base="${BASE_CKPT:-logs/m3/precision/2026-12-23_16-37-18_m3_v27_reverse/model_1500.pt}"
exec ../unitree_rl_mjlab/.venv/bin/python -u -m common.cli.train M3-Precision --m3-v28 \
  --env.scene.num-envs "${1:-4096}" --agent.max-iterations "${2:-3000}" \
  --agent.initial-actor "$base" --agent.teacher-actor "$base" \
  --agent.algorithm.learning-rate 0.000005 --agent.save-interval 500 \
  --agent.run-name "${3:-m3_v28_sim2real}"
