#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2
exec ../unitree_rl_mjlab/.venv/bin/python -u scripts/train.py M3-Proprio \
 --env.scene.num-envs "${1:-4096}" --agent.max-iterations "${2:-30000}" \
 --agent.initial-actor logs/m3/blind/2026-12-19_00-04-43_m3_blind_v12_ramp_tracking/model_59331.pt \
 --agent.run-name "${3:-m3_v13_steps_height}"
