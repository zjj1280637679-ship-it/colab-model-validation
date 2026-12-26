#!/bin/bash
# Bash on Linux. Execute inside direct/.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
sha256sum -c fixed.txt
sha256sum -c native_fixed.txt
sha256sum -c extra_fixed.txt
case "${1:-check}" in
check) python verify.py ;;
models)
 bash get_models.sh
 ;;
inference)
 # Keep the saved data intact. Run from an isolated copy.
 target=$(mktemp -d "$PWD/../rerun.XXXXXXXX")
 cp *.py *.sh *.txt model.sha256 "$target/"
 cp -R inputs "$target/"
 echo "New predictions in $target"
 cd "$target"
 mkdir results
 bash server_job.sh ready
 bash server_job.sh runmore
 bash start_native.sh native
 test "$(find native -name '*.json' |wc -l)" -eq 36
 ;;
scores)
 (
 cd ..
 if [ ! -s alt/w600k_r50.onnx ]; then python alt/get.py; fi
 sha256sum -c alt/checksum.txt
 python fine/fetch.py
 cd fine
 sha256sum -c asset_checksums.txt
 g++ -O3 -fPIC -shared raster.cpp -o raster.so
 )
 python score.py
 python native_score.py
 python wider.py
 python shuffle.py
 python examples.py
 python verify.py
 ;;
*) echo 'Usage: bash repeat.sh [check|models|inference|scores]' >&2;exit 2;;
esac
