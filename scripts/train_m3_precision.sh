#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2
exec ../unitree_rl_mjlab/.venv/bin/python -u scripts/train.py M3-Precision \
 --env.scene.num-envs "${1:-4096}" --agent.max-iterations "${2:-30000}" \
 --agent.initial-actor logs/m3/crest/2026-12-21_15-10-35_m3_v15_crest/model_2500.pt \
 --agent.run-name "${3:-m3_v16_precision}"
