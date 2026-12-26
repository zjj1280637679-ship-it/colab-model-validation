#!/bin/bash
set -e
bash boot_native.sh >/tmp/"$1"_server.log 2>&1 &
pid=$!
trap 'kill $pid 2>/dev/null || true' EXIT
for i in {1..120}; do
 if curl -sf http://127.0.0.1:18389/health >/dev/null 2>&1; then break;fi
 sleep 1
done
python -u "$1".py
