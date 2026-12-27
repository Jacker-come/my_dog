#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export M3_GAIT_PROFILE="${M3_GAIT_PROFILE:-cadence}"
P=${M3_PYTHON:-../unitree_rl_mjlab/.venv/bin/python}
base=m3/models/r65/model_65.pt
exec "$P" -u -m common.cli.train M3-Precision --m3-v35 \
  --env.scene.num-envs "${1:-512}" --agent.max-iterations "${2:-200}" \
  --agent.initial-actor "${BASE_CKPT:-m3/models/v34/lateral_teacher.pt}" --agent.teacher-actor "$base" \
  --agent.algorithm.schedule fixed --agent.algorithm.learning-rate "${LR:-0.0000005}" \
  --agent.save-interval "${SAVE:-500}" --agent.run-name "${3:-m3_v35_gait}"
