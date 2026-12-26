#!/bin/bash
set -e
cd /tmp/inference
while [ ! -f Qwen3-VL-2B-Instruct-Q4_K_M.gguf ]; do sleep 1; done
exec ./llama-b8413/llama-server -m Qwen3-VL-2B-Instruct-Q4_K_M.gguf --mmproj mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf --reasoning off --reasoning-budget 0 -ngl 0 --jinja -t 7 -tb 7 -np 6 -c 12288 -b 1024 -ub 512 --port 18389 --host 127.0.0.1 --image-min-tokens 32 --image-max-tokens 320 --no-webui --timeout 1200
