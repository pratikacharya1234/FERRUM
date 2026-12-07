#!/usr/bin/env bash
# Build stand-ins for libcuda, libcublas and libnvrtc that accept every call
# and do no math, for counting FERRUM's CUDA calls on a machine without a GPU:
#
#   bash tools/cuda_stub/build.sh /tmp/cudastub
#   LD_LIBRARY_PATH=/tmp/cudastub target/release/examples/gpu_profile --data input.txt
#
# Memory calls use host memory, kernels and GEMMs do nothing, so every value
# (losses included) is meaningless; the PROFILE call counts are not, since
# control flow in a training step does not depend on tensor values, except
# gradient clipping (a few launches when the norm exceeds the limit). Timings
# are not GPU timings. Never put this directory on LD_LIBRARY_PATH for a real run.
set -euo pipefail
out="${1:?usage: build.sh OUTPUT_DIR}"
mkdir -p "$out"
cc -O1 -shared -fPIC -w "$(dirname "$0")/stub.c" -o "$out/libcuda.so.1"
for n in libcuda.so libcublas.so libcublas.so.12 libcublas.so.11 libnvrtc.so libnvrtc.so.12 libnvrtc.so.11; do
    cp "$out/libcuda.so.1" "$out/$n"
done
echo "stub CUDA libraries in $out"
