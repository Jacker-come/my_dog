#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" OMP_NUM_THREADS=2
if (( ${2:-1000} >= 500 && ${SAVE:-500} >= 500 )); then
  export M3_AUTO_EVALUATE="${M3_AUTO_EVALUATE:-1}"
fi
base="${BASE_CKPT:-logs/m3/precision/2026-12-26_16-43-57_check_v33_c/model_24.pt}"
teacher="${TEACHER_CKPT:-logs/m3/precision/2026-12-26_16-43-57_check_v33_c/model_24.pt}"
exec ../unitree_rl_mjlab/.venv/bin/python -u -m common.cli.train M3-Precision --m3-v33 \
  --env.scene.num-envs "${1:-512}" --agent.max-iterations "${2:-1000}" \
  --agent.initial-actor "$base" --agent.teacher-actor "$teacher" \
  --agent.algorithm.learning-rate "${LR:-0.000001}" --agent.save-interval "${SAVE:-500}" \
  --agent.run-name "${3:-m3_v33_onset}"
