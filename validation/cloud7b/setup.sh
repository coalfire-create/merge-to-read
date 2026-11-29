#!/bin/bash
# One-time setup on a CUDA GPU VM. transformers 5.22.2 needs Python >= 3.11 -> uv-managed Python 3.12.
set -e
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv --clear --python 3.12 ~/venv
source ~/venv/bin/activate
uv pip install torch "transformers==5.22.2" "peft==0.21.2" accelerate numpy scipy huggingface_hub
python -c "import torch,transformers,peft;print(torch.__version__,torch.cuda.is_available(),transformers.__version__,peft.__version__)"
hf download Qwen/Qwen2.5-7B-Instruct --local-dir ~/models/Qwen2.5-7B-Instruct || huggingface-cli download Qwen/Qwen2.5-7B-Instruct --local-dir ~/models/Qwen2.5-7B-Instruct
nvidia-smi; free -g; df -h ~
