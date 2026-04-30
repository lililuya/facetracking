#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# Required inputs. Override these before running, for example:
# INPUT_ROOT=/data/videos OUTPUT_ROOT=/data/prescreen_out bash face_tracking_prescreen/examples/run_face_tracking_prescreen_parallel_example.sh
INPUT_ROOT="${INPUT_ROOT:-/data/videos}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/prescreen_out}"

# Parallelism controls.
# Single-GPU multi-process example: GPUS=0 WORKERS_PER_GPU=4
# Multi-GPU multi-process example: GPUS=0,1 WORKERS_PER_GPU=2
GPUS="${GPUS:-0,1}"
WORKERS_PER_GPU="${WORKERS_PER_GPU:-2}"

# Optional runtime controls.
PROVIDER="${PROVIDER:-buffalo_l}"
MIN_CLIP_SECONDS="${MIN_CLIP_SECONDS:-0.2}"
TARGET_FPS="${TARGET_FPS:-12}"
MAX_SAMPLES="${MAX_SAMPLES:-}"

if [[ ! -d "${INPUT_ROOT}" ]]; then
  echo "INPUT_ROOT does not exist: ${INPUT_ROOT}" >&2
  exit 1
fi

mkdir -p "${OUTPUT_ROOT}"

CMD=(
  python
  "${REPO_ROOT}/face_tracking_prescreen/run_face_tracking_prescreen.py"
  --input_root "${INPUT_ROOT}"
  --output_root "${OUTPUT_ROOT}"
  --provider "${PROVIDER}"
  --gpus "${GPUS}"
  --workers_per_gpu "${WORKERS_PER_GPU}"
  --min_clip_seconds "${MIN_CLIP_SECONDS}"
  --continue_on_error
)

if [[ -n "${TARGET_FPS}" ]]; then
  CMD+=(--target_fps "${TARGET_FPS}")
fi

if [[ -n "${MAX_SAMPLES}" ]]; then
  CMD+=(--max_samples "${MAX_SAMPLES}")
fi

echo "Running face_tracking_prescreen with parallel workers:"
printf '  %q' "${CMD[@]}"
printf '\n'

"${CMD[@]}"
