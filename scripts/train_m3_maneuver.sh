#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2
exec ../unitree_rl_mjlab/.venv/bin/python -u scripts/train.py M3-Maneuver \
 --env.scene.num-envs "${1:-4096}" --agent.max-iterations "${2:-30000}" \
 --agent.initial-actor logs/m3/proprio/2026-12-20_23-38-11_m3_v13_steps_height/model_29999.pt \
 --agent.run-name "${3:-m3_v14_maneuver}"
