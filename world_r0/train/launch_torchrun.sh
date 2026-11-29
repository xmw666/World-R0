#!/usr/bin/env bash
# Generic torchrun launcher (no hard-coded cluster IPs).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}/.."
export PYTHONPATH="${ROOT}/..:${PYTHONPATH:-}"

CONFIG="${CONFIG:-world_r0/train/configs/train_dual_teacher.yaml}"
NPROC="${NPROC_PER_NODE:-8}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
PYTHON="${PYTHON:-python}"

echo "CONFIG=${CONFIG} NNODES=${NNODES} NODE_RANK=${NODE_RANK} NPROC=${NPROC} MASTER=${MASTER_ADDR}:${MASTER_PORT}"

torchrun \
  --nnodes="${NNODES}" \
  --node_rank="${NODE_RANK}" \
  --nproc_per_node="${NPROC}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  -m world_r0.train.train_loop \
  --config "${CONFIG}" \
  "$@"
