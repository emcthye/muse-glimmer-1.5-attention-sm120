# Source this: . env/activate.sh   (MG_VENV = the Python environment, default .venv in this repo)
_R="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
export REPO_ROOT="$_R"
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.2}
export PATH="${MG_VENV:-$_R/.venv}/bin:$CUDA_HOME/bin:$PATH"
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$_R/.cache}"   # FlashInfer's compiled kernels
export TRITON_CACHE_DIR="$_R/.cache/triton"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
unset _R
