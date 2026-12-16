#!/usr/bin/env bash
# Start Triton Inference Server (CPU) with the generated model repository.
# Run 'uv run plant-disease export' first. Works in Git Bash / MSYS2 on Windows,
# Linux and macOS with Docker installed.
set -euo pipefail

TRITON_IMAGE="${TRITON_IMAGE:-nvcr.io/nvidia/tritonserver:25.06-py3}"
REPOSITORY_DIR="$(cd "$(dirname "$0")/../model_repository" && pwd -W 2>/dev/null || pwd)"

MSYS_NO_PATHCONV=1 docker run --rm \
  -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v "${REPOSITORY_DIR}:/models" \
  "${TRITON_IMAGE}" \
  tritonserver --model-repository=/models
