#!/bin/bash
# From direct/, on a new machine. Make /tmp/inference available first.
set -euo pipefail
mkdir -p /tmp/inference
python - <<'PY'
from downloads import get
for url in [
'https://huggingface.co/unsloth/Qwen3-VL-2B-Instruct-GGUF/resolve/main/Qwen3-VL-2B-Instruct-Q4_K_M.gguf',
'https://huggingface.co/ggml-org/Qwen3-VL-2B-Instruct-GGUF/resolve/main/mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf',
'https://github.com/ggml-org/llama.cpp/releases/download/b8413/llama-b8413-bin-ubuntu-x64.tar.gz']:
 get(url)
PY
checksum=$(realpath model.sha256)
cd /tmp/inference
sha256sum -c "$checksum"
tar -xzf llama-b8413-bin-ubuntu-x64.tar.gz
