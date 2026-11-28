#!/usr/bin/env bash
set -euo pipefail

if ! command -v nvcc >/dev/null 2>&1; then
  echo "Error: nvcc was not found. Install the CUDA Toolkit and add nvcc to PATH." >&2
  exit 1
fi

nvcc -O2 src/neural_network.cu -o neural_network
./neural_network
