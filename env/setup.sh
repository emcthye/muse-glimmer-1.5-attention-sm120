#!/bin/bash
# Two folders: .venv (vLLM main at the pinned commit from its prebuilt wheel, FlashInfer 0.7.7 as that commit pins it) and
# .venv-fi078 (FlashInfer 0.7.8, put in front of it for the kernel bench). Needs uv, git and CUDA Toolkit 13.2.
set -euo pipefail
cd "$(dirname "$0")/.."
C=de6c57b3a1b586527be2f66134be88f963e6b5dc
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.2}; export PATH=$CUDA_HOME/bin:$PATH
[ -d out/vllm ] || git clone --filter=blob:none https://github.com/vllm-project/vllm.git out/vllm
git -C out/vllm checkout -q $C
uv venv -p 3.12 .venv
. .venv/bin/activate
(cd out/vllm && VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_COMMIT=$C uv pip install -e . --torch-backend=auto)
uv pip install aiohttp numpy ninja pytest
uv pip install --target .venv-fi078 --no-deps flashinfer-python==0.7.8
echo "setup done"
