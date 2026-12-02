#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
# Override CUDA_ARCH for another GPU; compute_80 PTX supports newer NVIDIA GPUs.
"${NVCC:-nvcc}" -O3 -std=c++17 --fmad=false -arch="${CUDA_ARCH:-compute_80}" \
  native/rollout.cu -o build/rollout-worker
