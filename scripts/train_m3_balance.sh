#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2
exec ../unitree_rl_mjlab/.venv/bin/python -u scripts/train.py M3-Precision --m3-balance \
 --env.scene.num-envs "${1:-1024}" --agent.max-iterations "${2:-100}" \
 --agent.initial-actor logs/m3/precision/2026-12-21_16-39-01_m3_v16_side_step/model_5000.pt \
 --agent.algorithm.learning-rate 0.00001 --agent.save-interval 25 \
 --agent.run-name "${3:-m3_v18_balance}"
