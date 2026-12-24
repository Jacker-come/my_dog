#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2
exec ../unitree_rl_mjlab/.venv/bin/python -u scripts/train.py M3-Precision --m3-policy-only \
 --env.scene.num-envs "${1:-4096}" --agent.max-iterations "${2:-3000}" \
 --agent.initial-actor logs/m3/precision/2026-12-21_21-32-13_check_m3_v18_support/model_50.pt \
 --agent.algorithm.learning-rate 0.00001 --agent.save-interval 500 \
 --agent.run-name "${3:-m3_v21_policy}"
