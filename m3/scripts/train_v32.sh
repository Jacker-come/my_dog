#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" OMP_NUM_THREADS=2
if (( ${2:-10000} >= 500 && ${SAVE:-500} >= 500 )); then
  export M3_V32_EVALUATE="${M3_V32_EVALUATE:-1}"
fi
base="${BASE_CKPT:-logs/m3/precision/2026-12-26_02-03-02_m3_v31_flat_20000/model_10000.pt}"
teacher="${TEACHER_CKPT:-logs/m3/precision/2026-12-23_16-37-18_m3_v27_reverse/model_1500.pt}"
exec ../unitree_rl_mjlab/.venv/bin/python -u -m common.cli.train M3-Precision --m3-v32 \
  --env.scene.num-envs "${1:-512}" --agent.max-iterations "${2:-10000}" \
  --agent.initial-actor "$base" --agent.teacher-actor "$teacher" \
  --agent.algorithm.learning-rate "${LR:-0.000003}" --agent.save-interval "${SAVE:-500}" \
  --agent.run-name "${3:-m3_v32_flat}"
