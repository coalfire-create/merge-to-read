#!/bin/bash
# usage: bash run_genqa_7b.sh [smoke]   (from the unpacked validation/ directory)
set -e
source ~/venv/bin/activate
cd "$(dirname "$0")/.."
mkdir -p logs
sha256sum genqa_latebind.py data/genqa.json | tee logs/genqa7b_hashes.txt   # must equal fd1dfa26... / 7586397b...
grep -q '^fd1dfa26775221db626fa48c24f55a487f74e6a2bcb541c78307b7f049bd3680' logs/genqa7b_hashes.txt
grep -q '^7586397b6f788706d72700f003cf92a45e85f388f58084b5c4d55aec6a355560' logs/genqa7b_hashes.txt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export RESEARCH_MODEL_PATH=~/models/Qwen2.5-7B-Instruct RESEARCH_DTYPE=bfloat16 RESEARCH_DEVICE=cuda
if [ "$1" = smoke ]; then SMOKE=1 python -u genqa_latebind_scale.py 2>&1 | tee logs/genqa7b_smoke.log
else python -u genqa_latebind_scale.py 2>&1 | tee logs/genqa7b_full.log; fi
