# source env.sh  -> paths for training (k2 needs the NVIDIA libraries that pip put in the venv)
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export LD_LIBRARY_PATH=$(printf '%s:' "$ROOT"/.venv/lib/python3.12/site-packages/nvidia/*/lib)${LD_LIBRARY_PATH:-}
export PY="$ROOT/.venv/bin/python" PYTHON="$ROOT/.venv/bin/python"
export TRAIN="$ROOT/vendor/tinyasr/train" ICEFALL_ROOT="$ROOT/vendor/icefall"
# numba compiles the TDT loss kernel with NVVM from the pip package nvidia-cuda-nvcc-cu12
export CUDA_HOME="$ROOT/.venv/lib/python3.12/site-packages/nvidia/cuda_nvcc"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LD_LIBRARY_PATH="$CUDA_HOME/nvvm/lib64:$LD_LIBRARY_PATH"
export LD_LIBRARY_PATH="$ROOT/vendor/lib:$LD_LIBRARY_PATH"   # libcudart.so -> libcudart.so.12
