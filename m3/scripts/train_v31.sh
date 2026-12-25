#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" OMP_NUM_THREADS=2
base="${BASE_CKPT:-logs/m3/precision/2026-12-23_16-37-18_m3_v27_reverse/model_1500.pt}"
teacher="${TEACHER_CKPT:-$base}"
exec ../unitree_rl_mjlab/.venv/bin/python -u -m common.cli.train M3-Precision --m3-v31 \
  --env.scene.num-envs "${1:-4096}" --agent.max-iterations "${2:-2000}" \
  --agent.initial-actor "$base" --agent.teacher-actor "$teacher" \
  --agent.algorithm.learning-rate "${LR:-0.00001}" --agent.save-interval "${SAVE:-500}" \
  --agent.run-name "${3:-m3_v31_flat}"
