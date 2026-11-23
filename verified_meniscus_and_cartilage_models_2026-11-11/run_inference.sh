#!/usr/bin/env bash
# Raw joint inference only. Use run_segmentation.sh for the complete pipeline.
set -euo pipefail
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    printf 'Usage: bash %s INPUT_NIFTI OUTPUT_DIR [DEVICE]\n' "${0##*/}"
    exit 0
fi
if (( $# < 2 || $# > 3 )); then
    printf 'Usage: bash %s INPUT_NIFTI OUTPUT_DIR [DEVICE]\n' "${0##*/}" >&2
    exit 2
fi
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PYTHON_BIN=${PYTHON_BIN:-python}
MODEL=${MENISCUS_MODEL_PATH:-}
if [[ -z "$MODEL" ]]; then
    MODEL=$("$PYTHON_BIN" "$HERE/model_catalog.py" --task meniscus)
fi
exec "$PYTHON_BIN" -u "$HERE/inference_single.py" --model-path "$MODEL" \
    --input "$1" --output "$2/joint_seg.nii.gz" --device "${3:-auto}"
