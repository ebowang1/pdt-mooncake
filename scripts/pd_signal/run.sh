#!/usr/bin/env bash
# Run only in a fresh, private directory with two idle, reserved GPUs.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
role=${1:?p or d}; label=${2:?new label}; shift 2
[[ $role == p || $role == d ]] && [[ $label =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
[[ ! -e "$label-$role.log" && ! -e "$label-$role.jsonl" ]] || exit 3
exec > "$label-$role.log" 2>&1
gpu=${GPU:-3}
used=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
if [[ -n "$used" ]]; then echo "GPU $gpu BUSY"; exit 4; fi
export CUDA_VISIBLE_DEVICES=$gpu
export BASEP=/vllm-workspace/qos-results/p1-1216a
source /vllm-workspace/.sglang_venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1
export RDMAV_FORK_SAFE=1
export PYTHONPATH="$BASEP"
[[ $role == p ]] && export PYTHONPATH="$PWD"
export MC_NUM_QP_PER_EP=2 MC_MAX_WR=256 MC_SLICE_SIZE=65536
export MC_LOG_RDMA_READ_TIMING=0 MC_LOG_PAUSE_TIMING=0 MC_LOG_PAUSE_AUDIT=0
export OMP_NUM_THREADS=2
ulimit -l unlimited
date -u
echo "GPU=$gpu role=$role"
exec timeout 300 numactl --cpunodebind=0 python -B -u bench.py "$role" "$label" "$@"
