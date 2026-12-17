#!/usr/bin/env bash
# Convert the exported ONNX model to a TensorRT engine.
# Needs an NVIDIA GPU with compute capability >= 7.5 (e.g. a Colab/Kaggle T4)
# and either 'trtexec' or Polygraphy ('pip install tensorrt polygraphy').
#
# Usage: scripts/build_tensorrt.sh [onnx_path] [engine_path] [image_size] [max_batch]
set -euo pipefail

ONNX_PATH="${1:-models/model.onnx}"
ENGINE_PATH="${2:-models/model.plan}"
IMAGE_SIZE="${3:-128}"
MAX_BATCH="${4:-16}"
INPUT_NAME="images"

MIN_SHAPE="1x3x${IMAGE_SIZE}x${IMAGE_SIZE}"
OPT_SHAPE="$((MAX_BATCH / 2))x3x${IMAGE_SIZE}x${IMAGE_SIZE}"
MAX_SHAPE="${MAX_BATCH}x3x${IMAGE_SIZE}x${IMAGE_SIZE}"

if command -v trtexec >/dev/null 2>&1; then
  trtexec --onnx="${ONNX_PATH}" --saveEngine="${ENGINE_PATH}" --fp16 \
    --minShapes="${INPUT_NAME}:${MIN_SHAPE}" \
    --optShapes="${INPUT_NAME}:${OPT_SHAPE}" \
    --maxShapes="${INPUT_NAME}:${MAX_SHAPE}"
else
  polygraphy convert "${ONNX_PATH}" --fp16 -o "${ENGINE_PATH}" \
    --trt-min-shapes "${INPUT_NAME}:[${MIN_SHAPE//x/,}]" \
    --trt-opt-shapes "${INPUT_NAME}:[${OPT_SHAPE//x/,}]" \
    --trt-max-shapes "${INPUT_NAME}:[${MAX_SHAPE//x/,}]"
fi

echo "TensorRT engine saved to ${ENGINE_PATH}"
