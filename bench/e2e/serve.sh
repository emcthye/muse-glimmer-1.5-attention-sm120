#!/bin/bash
# Server of one arm: Muse Glimmer 1.5 30B NVFP4 with its drafter and image/video input on, 256K context, 4-bit KV cache.
# The mg_kern plug-in is loaded in EVERY arm; arms differ only in MG_KERN_DECODE / MG_KERN_PREFILL (stock | kernel.py).
# usage: GPU=<uuid> PORT=8467 DRAFTS=5 MG_KERN_DECODE=stock MG_KERN_PREFILL=stock [EAGER=1 MG_KERN_VERIFY=f] ./serve.sh <tag>
T=${1:?tag}; cd "$(dirname "$0")/../.."; mkdir -p out/server/logs; : "${MODEL_DIR:?folder that holds the two checkpoints}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:?gpu} HF_HUB_OFFLINE=1
export CUDA_HOME=/usr/local/cuda-13.2; export PATH=$PWD/.venv/bin:$CUDA_HOME/bin:$PATH
export VLLM_CACHE_ROOT=$PWD/.cache/vllm FLASHINFER_WORKSPACE_BASE=$PWD/.cache TRITON_CACHE_DIR=$PWD/.cache/triton
export VLLM_DISABLE_COMPILE_CACHE=1 VLLM_NO_USAGE_STATS=1 PYTHONPATH=$PWD/bench/e2e/plugin
export MG_KERN_DECODE=${MG_KERN_DECODE:-stock} MG_KERN_PREFILL=${MG_KERN_PREFILL:-stock}
P=${PORT:?port}; ss -ltn | grep -q ":$P " && { echo "port $P busy" >&2; exit 1; }
exec vllm serve $MODEL_DIR/Muse-Glimmer-1.5-30B-NVFP4 --served-model-name muse-glimmer-1.5 --kv-cache-dtype nvfp4_swa_fp8 \
  --speculative-config "{\"method\":\"dflash\",\"model\":\"$MODEL_DIR/Muse-Glimmer-1.5-30B-NVFP4-assistant\",\"num_speculative_tokens\":15,\"kv_cache_dtype\":\"nvfp4\",\"num_speculative_tokens_per_batch_size\":[[1,64,${DRAFTS:-5}]]}" \
  --max-model-len 262144 --gpu-memory-utilization ${GMU:-0.99} --max-num-batched-tokens 2048 --max-num-seqs ${MNS:-64} \
  --reasoning-parser muse_glimmer --tool-call-parser muse_glimmer --enable-auto-tool-choice ${EAGER:+--enforce-eager} \
  --host 127.0.0.1 --port $P $EXTRA > out/server/logs/serve-$T.log 2>&1
