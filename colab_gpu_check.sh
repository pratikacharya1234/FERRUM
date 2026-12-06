#!/usr/bin/env bash
# FERRUM GPU check for a Colab A100 (any NVIDIA GPU works; the log records which).
#
#   bash colab_gpu_check.sh [--cifar10 PATH]
#
# PATH (or the CIFAR10_PATH environment variable) is a CIFAR-10 binary
# dataset already on disk: the cifar-10-batches-bin directory, a directory
# containing it, or cifar-10-binary.tar.gz. Without it the script uses
# data/cifar-10-batches-bin, downloading it if missing.
#
# Runs, in order: GPU and commit info, Rust >= 1.83 setup, a release build with
# ferrum-core's `cuda` feature, the gpu_smoke example, the ferrum-cuda unit tests
# with FERRUM_REQUIRE_GPU=1 (a test that would skip fails instead), a matmul
# benchmark of FERRUM against PyTorch on the same GPU (F32, TF32, FP16), and a
# short CIFAR-10 training run on the GPU.
#
# Everything goes to gpu_check_<UTC date-time>.log in the repo root. The log
# ends with one line per check: PASS, FAIL or SKIP. A check that did not run
# is SKIP or FAIL, never PASS. The exit code is 0 only when every check passed.
# With no GPU the script stops at once with exit code 2.

set -uo pipefail

CIFAR_ARG="${CIFAR10_PATH:-}"
while [ $# -gt 0 ]; do
    case "$1" in
        --cifar10) CIFAR_ARG="${2:-}"; shift 2 ;;
        --cifar10=*) CIFAR_ARG="${1#*=}"; shift ;;
        -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1 (see --help)" >&2; exit 64 ;;
    esac
done
[ -n "$CIFAR_ARG" ] && CIFAR_ARG="$(cd "$(dirname "$CIFAR_ARG")" 2>/dev/null && pwd)/$(basename "$CIFAR_ARG")"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO" || exit 1
STAMP="$(date -u +%Y%m%d-%H%M%SZ)"
LOG="$REPO/gpu_check_${STAMP}.log"
exec > >(tee -a "$LOG") 2>&1

MIN_RUST="1.83.0"
export FERRUM_REQUIRE_GPU=1
# Defaults only: full-FP32 matmul and a real GPU run of gpu_smoke.
unset FERRUM_ALLOW_TF32 FERRUM_SMOKE_SELFTEST
# gpu_smoke checks in this commit; fewer passing means some did not run.
SMOKE_CHECKS=76
export CARGO_TERM_COLOR=never
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/lib64-nvidia:${LD_LIBRARY_PATH:-}"

CHECKS=()   # "STATUS|name|detail"
record() { CHECKS+=("$1|$2|$3"); echo ">>> $1: $2${3:+ ($3)}"; }
section() { echo; echo "=================================================================="; echo "== $*"; echo "=================================================================="; }

summary() {
    section "SUMMARY"
    local pass=0 fail=0 skip=0 c status name detail
    echo "commit:  ${COMMIT:-unknown}${DIRTY:+ (working tree has uncommitted changes)}"
    echo "GPU:     ${GPU_NAME:-none}"
    echo "log:     $LOG"
    echo
    for c in "${CHECKS[@]}"; do
        IFS='|' read -r status name detail <<<"$c"
        printf '%-5s %s%s\n' "$status" "$name" "${detail:+  -- $detail}"
        case "$status" in PASS) pass=$((pass+1));; FAIL) fail=$((fail+1));; *) skip=$((skip+1));; esac
    done
    echo
    echo "passed: $pass   failed: $fail   skipped: $skip"
    if [ "$fail" -eq 0 ] && [ "$skip" -eq 0 ] && [ "$pass" -gt 0 ]; then
        echo "RESULT: ALL $pass CHECKS PASSED"
        return 0
    fi
    echo "RESULT: NOT PASSED ($fail failed, $skip skipped)"
    return 1
}

# ── 1. Commit and GPU ─────────────────────────────────────────────────
section "Commit"
COMMIT="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
DIRTY=""
[ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ] && DIRTY=1
git log -1 --format='%H%n%an %ad%n%s' --date=iso 2>/dev/null || echo "not a git checkout"
git describe --always --dirty --tags 2>/dev/null || true
[ -n "$DIRTY" ] && { echo "WARNING: uncommitted changes:"; git status --short --untracked-files=no; }
date -u

section "GPU"
if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L 2>/dev/null | grep -q '^GPU '; then
    nvidia-smi 2>&1 || true
    echo
    echo "##################################################################"
    echo "## FAILED: NO NVIDIA GPU FOUND."
    echo "## nvidia-smi is missing or lists no GPU. Nothing was tested."
    echo "## In Colab: Runtime > Change runtime type > A100 GPU, then rerun."
    echo "##################################################################"
    record FAIL "GPU present" "nvidia-smi lists no GPU"
    summary
    exit 2
fi
nvidia-smi
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
record PASS "GPU present" "$GPU_NAME"
case "$GPU_NAME" in *A100*) ;; *) echo "NOTE: this GPU is not an A100.";; esac

# ── 2. Rust ───────────────────────────────────────────────────────────
section "Rust (need >= $MIN_RUST)"
[ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
rust_ok() {
    command -v rustc >/dev/null 2>&1 && command -v cargo >/dev/null 2>&1 || return 1
    local v; v="$(rustc --version | awk '{print $2}' | cut -d- -f1)"
    [ "$(printf '%s\n%s\n' "$MIN_RUST" "$v" | sort -V | head -1)" = "$MIN_RUST" ]
}
if ! rust_ok; then
    echo "rustc missing or older than $MIN_RUST: installing stable with rustup"
    if command -v rustup >/dev/null 2>&1; then
        rustup toolchain install stable --profile minimal && rustup default stable
    else
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
    fi
    . "$HOME/.cargo/env"
fi
if rust_ok; then
    rustc --version; cargo --version
    record PASS "Rust >= $MIN_RUST" "$(rustc --version)"
else
    record FAIL "Rust >= $MIN_RUST" "install failed"
    summary; exit 1
fi
command -v nvcc >/dev/null 2>&1 && nvcc --version | tail -2
ldconfig -p 2>/dev/null | grep -E 'libcuda\.so|libcublas\.so|libnvrtc\.so' | head -10

# ── 3. Build ──────────────────────────────────────────────────────────
section "Build (release, ferrum-core feature \"cuda\")"
BUILT=0
if cargo build --release --locked -p ferrum-examples -p ferrum-core --features ferrum-core/cuda \
        --example gpu_smoke --example gpu_matmul_bench --example cifar10; then
    if cargo tree --locked -p ferrum-examples -e features -i ferrum-core | grep -q 'ferrum-core feature "cuda"'; then
        record PASS "build with cuda feature" ""
        BUILT=1
    else
        record FAIL "build with cuda feature" "cargo tree does not show ferrum-core feature \"cuda\""
    fi
else
    record FAIL "build with cuda feature" "cargo build failed"
fi
EX="$REPO/target/release/examples"

# ── 4. gpu_smoke ──────────────────────────────────────────────────────
section "gpu_smoke (GPU vs CPU, every dispatched op)"
if [ "$BUILT" = 1 ]; then
    out="$("$EX/gpu_smoke" 2>&1)"; rc=$?
    echo "$out"
    line="$(echo "$out" | grep -E '^[0-9]+ passed, [0-9]+ failed$' | tail -1)"
    if echo "$out" | grep -qE 'SKIPPED|SELF-TEST'; then
        record FAIL "gpu_smoke" "did not run on the GPU"
    elif [ $rc -eq 0 ] && [[ "$line" =~ ^([0-9]+)\ passed,\ 0\ failed$ ]] && [ "${BASH_REMATCH[1]}" -eq "$SMOKE_CHECKS" ]; then
        record PASS "gpu_smoke" "$line"
    else
        record FAIL "gpu_smoke" "exit $rc${line:+, $line}"
    fi
else
    record SKIP "gpu_smoke" "build failed"
fi

# ── 5. ferrum-cuda unit tests ─────────────────────────────────────────
section "ferrum-cuda unit tests (FERRUM_REQUIRE_GPU=1: no early-return skips)"
# The tests that return early without a GPU. Each must appear as "... ok".
GPU_TESTS=(
    cublas::tests::test_cublas_handle_creation
    cublas::tests::test_cublas_sgemm_when_gpu_available
    cuda_device::tests::test_device_creation_when_available
    cuda_memory::tests::test_buffer_allocation_when_gpu_available
    cuda_memory::tests::test_host_device_copy_when_gpu_available
    fusion::compiler::tests::test_compile_simple_kernel
    fusion::tests::test_fuse_and_compile
    fusion::tests::test_fusion_engine_creation
    graph::tests::test_graph_capture_and_launch
    graph::tests::test_graph_runner
    kernel_launch::tests::test_binary_kernel_when_gpu_available
    kernel_launch::tests::test_reduce_sum_kernel_when_gpu_available
    stream::tests::test_event_creation
    stream::tests::test_event_record_and_query
    stream::tests::test_stream_creation
    stream::tests::test_stream_pool
    stream::tests::test_stream_synchronize
    tensor::tests::test_tensor_creation
    tensor::tests::test_tensor_from_host
)
out="$(cargo test --locked -p ferrum-cuda --lib --no-fail-fast -- --test-threads=1 2>&1)"; rc=$?
echo "$out"
result="$(echo "$out" | grep -E '^test result:' | tail -1)"
missing=()
for t in "${GPU_TESTS[@]}"; do
    echo "$out" | grep -qxF "test $t ... ok" || missing+=("$t")
done
if [ $rc -eq 0 ] && [ ${#missing[@]} -eq 0 ]; then
    record PASS "ferrum-cuda tests" "${result#test result: }; all ${#GPU_TESTS[@]} GPU tests ran and passed"
else
    record FAIL "ferrum-cuda tests" "exit $rc; ${#missing[@]} of ${#GPU_TESTS[@]} GPU tests not ok: ${missing[*]:-none}"
fi

# ── 6. Matmul benchmark: FERRUM vs PyTorch ────────────────────────────
section "Matmul benchmark: FERRUM"
FERRUM_BENCH=""
if [ "$BUILT" = 1 ]; then
    FERRUM_BENCH="$("$EX/gpu_matmul_bench" 2>&1)"; frc=$?
    echo "$FERRUM_BENCH"; echo "(exit $frc)"
fi
section "Matmul benchmark: PyTorch"
PY="$(command -v python3 || command -v python)"
TORCH_BENCH=""
if [ -n "$PY" ] && "$PY" -c 'import torch' 2>/dev/null; then
    TORCH_BENCH="$("$PY" ferrum-examples/examples/gpu_matmul_bench.py 2>&1)"; trc=$?
    echo "$TORCH_BENCH"; echo "(exit $trc)"
else
    echo "PyTorch is not importable (Colab ships it; run: pip install torch)."
fi

bench_status() {  # $1 = bench output, $2 = impl, $3 = mode
    local lines n ok fail uns
    lines="$(echo "$1" | grep -E "^BENCH impl=$2 mode=$3 ")"
    n=$(echo -n "$lines" | grep -c '^BENCH' || true)
    ok=$(echo -n "$lines" | grep -c 'status=ok' || true)
    fail=$(echo -n "$lines" | grep -c 'status=FAIL' || true)
    uns=$(echo -n "$lines" | grep -c 'status=unsupported' || true)
    if [ "$n" -eq 0 ]; then echo "FAIL|no results"
    elif [ "$fail" -gt 0 ]; then echo "FAIL|$fail of $n shapes failed"
    elif [ "$uns" -eq "$n" ]; then echo "SKIP|not supported on this GPU"
    elif [ "$ok" -eq "$n" ]; then echo "PASS|$n shapes"
    else echo "FAIL|$ok ok, $uns unsupported of $n"
    fi
}
for impl_mode in ferrum:f32 ferrum:tf32 ferrum:f16 ferrum:tensor_f32 ferrum:tensor_tf32 pytorch:f32 pytorch:tf32 pytorch:f16; do
    impl="${impl_mode%%:*}"; mode="${impl_mode#*:}"
    if [ "$impl" = ferrum ]; then src="$FERRUM_BENCH"; else src="$TORCH_BENCH"; fi
    if [ "$impl" = ferrum ] && [ "$BUILT" != 1 ]; then record SKIP "matmul $impl $mode" "build failed"; continue; fi
    if [ "$impl" = pytorch ] && [ -z "$TORCH_BENCH" ]; then record FAIL "matmul $impl $mode" "PyTorch not available"; continue; fi
    IFS='|' read -r st det <<<"$(bench_status "$src" "$impl" "$mode")"
    if [ "$det" = "no results" ]; then
        if [ "$impl" = ferrum ]; then det="no results, bench exit ${frc:-?}"; else det="no results, bench exit ${trc:-?}"; fi
    fi
    record "$st" "matmul $impl $mode" "$det"
done

section "Matmul comparison (GFLOP/s, same GPU; ratio = FERRUM / PyTorch)"
printf '%-12s %-16s %12s %12s %8s\n' mode shape ferrum pytorch ratio
gf() { echo "$1" | grep -E "^BENCH impl=$2 mode=$3 shape=$4 " | sed -n 's/.* gflops=\([^ ]*\).*/\1/p' | head -1; }
for mode in f32 tf32 tensor_f32 tensor_tf32 f16; do
    for shape in $(echo "$FERRUM_BENCH" | grep -E "^BENCH impl=ferrum mode=$mode " | sed -n 's/.* shape=\([^ ]*\).*/\1/p'); do
        f="$(gf "$FERRUM_BENCH" ferrum "$mode" "$shape")"
        p="$(gf "$TORCH_BENCH" pytorch "${mode#tensor_}" "$shape")"
        r="-"
        [[ "$f" =~ ^[0-9.]+$ && "$p" =~ ^[0-9.]+$ ]] && r="$(awk -v a="$f" -v b="$p" 'BEGIN{ if (b>0) printf "%.2f", a/b; else print "-" }')"
        printf '%-12s %-16s %12s %12s %8s\n' "$mode" "$shape" "${f:--}" "${p:--}" "$r"
    done
done
echo "tensor_* is Tensor::matmul (the training path), compared with PyTorch f32 / tf32."
echo "rel_err per FERRUM line is against an f64 reference; see gpu_matmul_bench.rs for tolerances."

# ── 7. CIFAR-10 on GPU ────────────────────────────────────────────────
section "CIFAR-10 short run on GPU"
CIFAR_DIR="$REPO/data/cifar-10-batches-bin"
cifar_ok() { [ -f "$1/data_batch_1.bin" ] && [ -f "$1/test_batch.bin" ]; }
if [ -n "$CIFAR_ARG" ]; then
    echo "Pre-downloaded CIFAR-10: $CIFAR_ARG"
    if [ -f "$CIFAR_ARG" ]; then
        mkdir -p "$REPO/data" && tar xzf "$CIFAR_ARG" -C "$REPO/data" || echo "could not extract $CIFAR_ARG"
    elif cifar_ok "$CIFAR_ARG"; then
        CIFAR_DIR="$CIFAR_ARG"
    elif cifar_ok "$CIFAR_ARG/cifar-10-batches-bin"; then
        CIFAR_DIR="$CIFAR_ARG/cifar-10-batches-bin"
    else
        echo "no data_batch_1.bin and test_batch.bin in $CIFAR_ARG or $CIFAR_ARG/cifar-10-batches-bin"
    fi
fi
if [ -n "$CIFAR_ARG" ] && ! cifar_ok "$CIFAR_DIR"; then
    :   # a given path that does not work is a failure, not a silent download
elif ! cifar_ok "$CIFAR_DIR"; then
    echo "Downloading CIFAR-10 (~170 MB, resumable)..."
    mkdir -p "$REPO/data"
    curl -fL -C - --retry 3 -o "$REPO/data/cifar-10-binary.tar.gz" \
        https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz \
        && tar xzf "$REPO/data/cifar-10-binary.tar.gz" -C "$REPO/data"
fi
if [ "$BUILT" != 1 ]; then
    record SKIP "CIFAR-10 on GPU" "build failed"
elif ! cifar_ok "$CIFAR_DIR"; then
    if [ -n "$CIFAR_ARG" ]; then why="no dataset at $CIFAR_ARG"; else why="dataset download failed"; fi
    record FAIL "CIFAR-10 on GPU" "$why"
else
    out="$(CIFAR10_DEVICE=cuda CIFAR10_DIR="$CIFAR_DIR" CIFAR10_TRAIN=5000 CIFAR10_TEST=1000 \
           CIFAR10_EPOCHS=3 CIFAR10_MIN_ACC=0.25 "$EX/cifar10" 2>&1)"; rc=$?
    echo "$out"
    last="$(echo "$out" | grep -E '^Epoch [0-9]+/[0-9]+:' | tail -1)"
    if ! echo "$out" | grep -qx 'Device: cuda:0'; then
        record FAIL "CIFAR-10 on GPU" "did not run on cuda:0"
    elif [ $rc -eq 0 ] && echo "$last" | grep -q '^Epoch 3/3:'; then
        record PASS "CIFAR-10 on GPU" "$last"
    else
        record FAIL "CIFAR-10 on GPU" "exit $rc${last:+; $last}"
    fi
fi

summary
exit $?
