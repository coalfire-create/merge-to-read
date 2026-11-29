#!/bin/bash
# usage: bash run_7b.sh [smoke]   (from the unpacked validation/ directory)
set -e
source ~/venv/bin/activate
cd "$(dirname "$0")/.."
sha256sum cash_regmean_real_scale.py | tee logs/7b_script_hash.txt   # must equal 2d4217ac... (PREREG_HASHES.txt)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export RESEARCH_MODEL_PATH=~/models/Qwen2.5-7B-Instruct RESEARCH_DTYPE=bfloat16 RESEARCH_DEVICE=cuda RCR_SEEDS=0,1
mkdir -p logs
if [ "$1" = smoke ]; then SMOKE=1 python -u cash_regmean_real_scale.py 2>&1 | tee logs/7b_smoke.log
else python -u cash_regmean_real_scale.py 2>&1 | tee logs/7b_full.log; fi
