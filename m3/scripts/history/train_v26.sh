#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" OMP_NUM_THREADS=2
run="${BASE_RUN:-2026-12-22_14-35-11_m3_v25_ppo}"
checkpoint="${BASE_CKPT:-model_9999.pt}"
teacher="${TEACHER:-logs/m3/precision/${run}/${checkpoint}}"
lr="${LR:-0.000003}"
exec ../unitree_rl_mjlab/.venv/bin/python -u -m common.cli.train M3-Precision --m3-v25 \
  --env.scene.num-envs "${1:-4096}" --agent.max-iterations "${2:-30000}" \
  --agent.resume True --agent.load-run "$run" --agent.load-checkpoint "$checkpoint" \
  --agent.teacher-actor "$teacher" \
  --agent.algorithm.learning-rate "$lr" --agent.save-interval 500 \
  --agent.run-name "${3:-m3_v26_backward_anchor}"
