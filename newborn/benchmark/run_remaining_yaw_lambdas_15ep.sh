#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dataset_dir="${1:-/home/jocareher/Downloads/obbabyface_v2}"
cd "$repo_dir"
mkdir -p runs

python -u benchmark/yaw_lambda_ablation.py \
  --root_dir "$dataset_dir" \
  --run_prefix yaw_cls_15ep_no_compile \
  --values 0.01 0.5 \
  --epochs 15 \
  --patience 40 \
  --skip-compile \
  --skip-val-map \
  --retry-incomplete \
  2>&1 | tee runs/yaw_cls_15ep_no_compile.log
