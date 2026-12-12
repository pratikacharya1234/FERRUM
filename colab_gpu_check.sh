#!/usr/bin/env bash
# FERRUM GPU check for a Colab GPU runtime (any NVIDIA GPU; the log records which).
#
#   bash colab_gpu_check.sh [--cifar10 PATH] [--shakespeare FILE]
#
# PATH (or the CIFAR10_PATH environment variable) is a CIFAR-10 binary
# dataset already on disk: the cifar-10-batches-bin directory, a directory
# containing it, or cifar-10-binary.tar.gz. Without it the script uses
# data/cifar-10-batches-bin, downloading it if missing.
#
# FILE (or SHAKESPEARE_PATH) is Tiny Shakespeare's input.txt. Without it the
# script uses data/tinyshakespeare/input.txt, downloading it if missing.
#
# Runs, in order: GPU and commit info, Rust >= 1.83 setup, a release build with
# ferrum-core's `cuda` feature, the gpu_smoke example, the ferrum-cuda unit tests
# with FERRUM_REQUIRE_GPU=1 (a test that would skip fails instead), a matmul
# benchmark of FERRUM against PyTorch on the same GPU (F32, TF32, FP16), a
# short CIFAR-10 training run on the GPU, and 200 steps of train_shakespeare on
# the GPU in FERRUM and in PyTorch (same model, weights and batches), which
# must reach the loss in LM_MAX_LOSS; both report tokens/s.
#
# Everything goes to gpu_check_<UTC date-time>.log in the repo root. The log
# ends with one line per check: PASS, FAIL, SKIP, NA or OFF. A check that did
# not run is SKIP or FAIL, never PASS. NA is a check that does not apply to
# this GPU (TF32 matmuls below compute capability 8.0) and OFF one turned off
# by an environment variable; neither stops a pass. The exit code is 0 only
# when no check failed or was skipped. With no GPU the script stops at once
# with exit code 2. Logs are never deleted or overwritten.

set -uo pipefail

CIFAR_ARG="${CIFAR10_PATH:-}"
SHAKES_ARG="${SHAKESPEARE_PATH:-}"
while [ $# -gt 0 ]; do
    case "$1" in
        --cifar10) CIFAR_ARG="${2:-}"; shift 2 ;;
        --cifar10=*) CIFAR_ARG="${1#*=}"; shift ;;
        --shakespeare) SHAKES_ARG="${2:-}"; shift 2 ;;
        --shakespeare=*) SHAKES_ARG="${1#*=}"; shift ;;
        -h|--help) sed -n '2,28p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1 (see --help)" >&2; exit 64 ;;
    esac
done
[ -n "$CIFAR_ARG" ] && CIFAR_ARG="$(cd "$(dirname "$CIFAR_ARG")" 2>/dev/null && pwd)/$(basename "$CIFAR_ARG")"
[ -n "$SHAKES_ARG" ] && SHAKES_ARG="$(cd "$(dirname "$SHAKES_ARG")" 2>/dev/null && pwd)/$(basename "$SHAKES_ARG")"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO" || exit 1
STAMP="$(date -u +%Y%m%d-%H%M%SZ)"
LOG="$REPO/gpu_check_${STAMP}.log"
exec > >(tee -a "$LOG") 2>&1

MIN_RUST="1.83.0"
export FERRUM_REQUIRE_GPU=1
# Defaults only: full-FP32 matmul, fused RMSNorm, fused RoPE, fused attention softmax, multi-tensor AdamW and a real GPU run of gpu_smoke.
unset FERRUM_ALLOW_TF32 FERRUM_SMOKE_SELFTEST FERRUM_RMSNORM_COMPOSED FERRUM_ROPE_COMPOSED FERRUM_ATTN_SOFTMAX_COMPOSED FERRUM_OPTIM_COMPOSED
# gpu_smoke checks in this commit; fewer passing means some did not run.
SMOKE_CHECKS=585
export CARGO_TERM_COLOR=never
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/lib64-nvidia:${LD_LIBRARY_PATH:-}"

# classify_check and summarize_checks (also run against saved logs by
# tools/gpu_check/test_summary.sh).
. "$REPO/tools/gpu_check/summary.sh"
CHECKS=()   # "STATUS|name|detail"
GPU_CC=""   # compute capability, e.g. 7.5
record() {
    local st; st="$(classify_check "$1" "$2" "$GPU_CC")"
    CHECKS+=("$st|$2|$3"); echo ">>> $st: $2${3:+ ($3)}"
}
# Run a command; its combined output goes to $out and its exit status to $rc.
# Through a file, with NUL bytes dropped: `out="$(cmd)"` makes bash warn
# "ignored null byte in input" when a program prints one.
run_capture() {
    local f; f="$(mktemp)"
    "$@" >"$f" 2>&1; rc=$?
    out="$(tr -d '\000' <"$f")"
    rm -f "$f"
}
# Wall time of each section, for the summary.
STEP_NAMES=(); STEP_SECS=(); CUR_STEP=""; CUR_T0=0
section() {
    local now; now="$(date +%s)"
    if [ -n "$CUR_STEP" ]; then STEP_NAMES+=("$CUR_STEP"); STEP_SECS+=($((now - CUR_T0))); fi
    CUR_STEP="$*"; CUR_T0="$now"
    echo; echo "=================================================================="; echo "== $*"; echo "=================================================================="
}

summary() {
    section "SUMMARY"
    echo "commit:  ${COMMIT:-unknown}${DIRTY:+ (working tree has uncommitted changes)}"
    echo "GPU:     ${GPU_NAME:-none}${GPU_CC:+ (compute capability $GPU_CC)}"
    echo "log:     $LOG"
    echo
    echo "Time per step:"
    local i total=0
    for i in "${!STEP_NAMES[@]}"; do
        printf '  %6ss  %s\n' "${STEP_SECS[$i]}" "${STEP_NAMES[$i]}"
        total=$((total + STEP_SECS[i]))
    done
    printf '  %6ss  total\n' "$total"
    echo
    summarize_checks "${CHECKS[@]}"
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
    echo "## In Colab: Runtime > Change runtime type > a GPU, then rerun."
    echo "##################################################################"
    record FAIL "GPU present" "nvidia-smi lists no GPU"
    summary
    exit 2
fi
nvidia-smi
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
GPU_CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' ')"
record PASS "GPU present" "$GPU_NAME"

section "PyTorch settings (the comparison side)"
# What every PyTorch run below uses. train_shakespeare.py pins these itself;
# gpu_matmul_bench.py turns TF32 on only for its own "tf32" rows.
PY="$(command -v python3 || command -v python)"
if [ -n "$PY" ] && "$PY" -c 'import torch' 2>/dev/null; then
    "$PY" ferrum-examples/examples/train_shakespeare.py --print-settings 2>&1 | tr -d '\000'
    tf32="full FP32"; [ "${FERRUM_ALLOW_TF32:-}" = 1 ] && tf32="TF32 allowed (FERRUM_ALLOW_TF32=1)"
    cache="on"; [ "${FERRUM_CUDA_CACHE:-}" = 0 ] && cache="off (FERRUM_CUDA_CACHE=0)"
    echo "FERRUM_SETTINGS Tensor::matmul=$tf32 dtype=float32 caching_allocator=$cache"
else
    echo "PyTorch is not importable; the PyTorch checks below will fail."
fi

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
        --example gpu_smoke --example gpu_matmul_bench --example cifar10 --example train_shakespeare \
        --example gpu_profile; then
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
    run_capture "$EX/gpu_smoke"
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
run_capture cargo test --locked -p ferrum-cuda --lib --no-fail-fast -- --test-threads=1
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

# GPU clocks, power, temperature and throttle reasons, logged at the start
# and end of the benchmark sections (6-9) and before the profile, to tell a
# slower session from a slower build. Logging only; nothing is checked.
# Newer drivers call the throttle reasons clocks_event_reasons; older ones
# only know clocks_throttle_reasons.
gpu_clocks() {
    local q="clocks.sm,clocks.mem,power.draw,temperature.gpu"
    local line
    line="$(nvidia-smi --query-gpu="$q,clocks_event_reasons.active,clocks_event_reasons.sw_power_cap,clocks_event_reasons.hw_slowdown,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.hw_power_brake_slowdown" --format=csv,noheader 2>/dev/null | head -1)" \
        || line=""
    if [ -z "$line" ] || [[ "$line" == *"Field"* ]]; then
        line="$(nvidia-smi --query-gpu="$q,clocks_throttle_reasons.active,clocks_throttle_reasons.sw_power_cap,clocks_throttle_reasons.hw_slowdown,clocks_throttle_reasons.sw_thermal_slowdown,clocks_throttle_reasons.hw_thermal_slowdown,clocks_throttle_reasons.hw_power_brake_slowdown" --format=csv,noheader 2>&1 | head -1)"
    fi
    echo "GPU_CLOCKS at=$1 $(date -u +%H:%M:%SZ) sm,mem,power,temp,reasons_active,sw_power_cap,hw_slowdown,sw_thermal,hw_thermal,hw_power_brake: $line"
}

# Background GPU sampler around each timed run: nvidia-smi every 250 ms,
# then one GPU_SAMPLES line with min/median/max SM clock, power and
# temperature over the run. Logging only. Runs the command in this shell,
# so run_capture's $out and $rc are kept.
sample_stat() {  # $1 = column, $2 = file -> "min/median/max" or "n/a"
    cut -d, -f"$1" "$2" | tr -d ' ' | grep -E '^[0-9]+(\.[0-9]+)?$' | sort -n |
        awk '{ a[NR] = $1 } END { if (NR == 0) { print "n/a"; exit }
             m = (NR % 2) ? a[(NR + 1) / 2] : (a[NR / 2] + a[NR / 2 + 1]) / 2
             printf "%s/%s/%s", a[1], m, a[NR] }'
}
sampled() {  # $1 = section name, then the command
    local name="$1"; shift
    local f pid; f="$(mktemp)"
    nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader,nounits -lms 250 >"$f" 2>/dev/null &
    pid=$!
    "$@"
    kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    echo "GPU_SAMPLES section=$name n=$(grep -c . "$f") sm_mhz(min/med/max)=$(sample_stat 1 "$f") power_w=$(sample_stat 2 "$f") temp_c=$(sample_stat 3 "$f")"
    rm -f "$f"
}

# ── 6. Matmul benchmark: FERRUM vs PyTorch ────────────────────────────
section "Matmul benchmark: FERRUM"
gpu_clocks benchmarks_start
FERRUM_BENCH=""
if [ "$BUILT" = 1 ]; then
    sampled matmul_ferrum run_capture "$EX/gpu_matmul_bench"; FERRUM_BENCH="$out"; frc=$rc
    echo "$FERRUM_BENCH"; echo "(exit $frc)"
fi
section "Matmul benchmark: PyTorch"
TORCH_BENCH=""
if [ -n "$PY" ] && "$PY" -c 'import torch' 2>/dev/null; then
    sampled matmul_pytorch run_capture "$PY" ferrum-examples/examples/gpu_matmul_bench.py; TORCH_BENCH="$out"; trc=$rc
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

# ── 7. train_shakespeare on GPU: FERRUM and PyTorch ───────────────────
section "train_shakespeare on GPU: 200 steps, FERRUM and PyTorch"
SHAKES_URL="https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
SHAKES_SHA256="86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
SHAKES="${SHAKES_ARG:-$REPO/data/tinyshakespeare/input.txt}"
# Default model (128 wide, 5 layers, 4 heads, batch 16 x 128 tokens), 200 steps.
LM_ARGS=(--steps 200 --warmup 20 --eval-every 100 --eval-batches 10 --sample-len 200)
# Pass: the mean training loss of steps 191-200 (one batch is noisy) is at
# most this. A CPU run of the same command at this commit reached LM_CPU_LOSS.
# At step 0 the loss is 4.19 (ln 65 = 4.17, uniform over the 65 characters);
# a model that learned only character frequencies sits near 3.3. 2.15 leaves
# 0.12 for GPU/CPU float differences, which gpu_smoke bounds far tighter.
LM_MAX_LOSS=2.15
LM_CPU_LOSS=2.0289
if [ -z "$SHAKES_ARG" ] && [ ! -f "$SHAKES" ]; then
    echo "Downloading Tiny Shakespeare (1.1 MB)..."
    mkdir -p "$(dirname "$SHAKES")"
    curl -fsSL --retry 3 -o "$SHAKES" "$SHAKES_URL" || rm -f "$SHAKES"
fi
SHAKES_OK=0
if [ -f "$SHAKES" ]; then
    got="$(sha256sum "$SHAKES" | awk '{print $1}')"
    if [ "$got" = "$SHAKES_SHA256" ]; then SHAKES_OK=1; else echo "SHA-256 of $SHAKES is $got, expected $SHAKES_SHA256"; fi
fi
# "RESULT device=.. steps=.. final_loss=.. mean_loss_last10=.. tokens_per_sec=.." -> value of key $2
result_field() { echo "$1" | grep -E '^RESULT ' | tail -1 | tr ' ' '\n' | sed -n "s/^$2=//p"; }
lm_status() {  # $1 = output, $2 = rc, $3 = expected device string -> "STATUS|detail"
    local res loss tps steps dev
    res="$(echo "$1" | grep -E '^RESULT ' | tail -1)"
    loss="$(result_field "$1" mean_loss_last10)"; tps="$(result_field "$1" tokens_per_sec)"
    steps="$(result_field "$1" steps)"; dev="$(result_field "$1" device)"
    if [ -z "$res" ]; then echo "FAIL|exit $2, no RESULT line"
    elif [ "$2" -ne 0 ]; then echo "FAIL|exit $2; $res"
    elif [ "$dev" != "$3" ]; then echo "FAIL|ran on $dev, not $3"
    elif [ "$steps" != 200 ]; then echo "FAIL|$steps steps, not 200"
    elif awk -v l="$loss" -v m="$LM_MAX_LOSS" 'BEGIN{ exit !(l != "" && l+0 <= m+0) }'; then
        echo "PASS|loss(191-200) $loss <= $LM_MAX_LOSS, $tps tokens/s"
    else echo "FAIL|loss(191-200) $loss > $LM_MAX_LOSS, $tps tokens/s"
    fi
}
FERRUM_LM=""; TORCH_LM=""
if [ "$BUILT" != 1 ]; then
    record SKIP "train_shakespeare FERRUM GPU" "build failed"
elif [ "$SHAKES_OK" != 1 ]; then
    record FAIL "train_shakespeare FERRUM GPU" "no Tiny Shakespeare at $SHAKES"
else
    sampled train_ferrum run_capture "$EX/train_shakespeare" --data "$SHAKES" --out "$REPO/target/shakespeare_ferrum_gpu" \
        --device cuda --ckpt-every 200 "${LM_ARGS[@]}"
    echo "$out"; FERRUM_LM="$out"
    IFS='|' read -r st det <<<"$(lm_status "$out" "$rc" "Cuda(0)")"
    record "$st" "train_shakespeare FERRUM GPU" "$det"
fi
if [ "$SHAKES_OK" != 1 ]; then
    record FAIL "train_shakespeare PyTorch GPU" "no Tiny Shakespeare at $SHAKES"
elif [ -z "$PY" ] || ! "$PY" -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)' 2>/dev/null; then
    record FAIL "train_shakespeare PyTorch GPU" "PyTorch with CUDA not available"
else
    sampled train_pytorch run_capture "$PY" ferrum-examples/examples/train_shakespeare.py --data "$SHAKES" \
        --out "$REPO/target/shakespeare_torch_gpu" --device cuda "${LM_ARGS[@]}"
    echo "$out"; TORCH_LM="$out"
    IFS='|' read -r st det <<<"$(lm_status "$out" "$rc" "cuda")"
    record "$st" "train_shakespeare PyTorch GPU" "$det"
fi
section "train_shakespeare comparison (same GPU; ratio = FERRUM / PyTorch)"
printf '%-24s %12s %12s %8s\n' metric ferrum pytorch ratio
for key in tokens_per_sec mean_loss_last10 final_loss; do
    f="$(result_field "$FERRUM_LM" "$key")"; p="$(result_field "$TORCH_LM" "$key")"
    r="-"
    [[ "$f" =~ ^[0-9.]+$ && "$p" =~ ^[0-9.]+$ ]] && r="$(awk -v a="$f" -v b="$p" 'BEGIN{ if (b>0) printf "%.2f", a/b; else print "-" }')"
    printf '%-24s %12s %12s %8s\n' "$key" "${f:--}" "${p:--}" "$r"
done
echo "CPU reference for loss(191-200): $LM_CPU_LOSS. tokens_per_sec counts step time after the first 10 steps."
if [ -f "$REPO/target/shakespeare_ferrum_gpu/metrics.jsonl" ] && [ -f "$REPO/target/shakespeare_torch_gpu/metrics.jsonl" ]; then
    # Same weights and batches: the curves should track each other.
    "$PY" - "$REPO/target/shakespeare_ferrum_gpu/metrics.jsonl" "$REPO/target/shakespeare_torch_gpu/metrics.jsonl" <<'PYEOF'
import json, sys
def losses(path):
    return {r["step"]: r["loss"] for r in map(json.loads, open(path)) if "loss" in r and r["loss"] is not None}
f, t = losses(sys.argv[1]), losses(sys.argv[2])
common = sorted(set(f) & set(t))
if common:
    d = [abs(f[s] - t[s]) for s in common]
    print(f"per-step |loss FERRUM - loss PyTorch| over {len(common)} steps: "
          f"step 1 {d[0]:.2e}, max {max(d):.2e}, mean {sum(d) / len(d):.2e}")
PYEOF
fi

# ── 8. Profile one training step, batch 16 and batch 256 ──────────────
section "Profile: one train_shakespeare step on GPU (batch 16 and 256)"
gpu_clocks profile_start
# Per batch size: counts per step (kernel launches, cuBLAS calls,
# cuMemAlloc/cuMemFree, copies and bytes, syncs) from ferrum_core::gpu::stats;
# then the same steps with a device sync around every call, to split the time
# into cuBLAS, NVRTC kernels, copies, alloc/free and host; then per-op
# attribution of those profiled steps: top 15 ops by launch count and by GPU
# time, launches per phase (forward, backward, optimizer) and layer type, and
# a PROFILE_OPS line; then per launch (op, phase, layer, operand shapes,
# strides and layout, bytes) the top 30 groups by GPU time with achieved GB/s
# and percent of the peak from the device attributes, and a PROFILE_LAUNCHES
# line. At each batch size both groupings must sum to the launch counter.
for B in 16 256; do
    echo; echo "---- gpu_profile --profile, batch $B ----"
    if [ "$BUILT" != 1 ]; then
        record SKIP "profile one step batch $B" "build failed"; continue
    elif [ "$SHAKES_OK" != 1 ]; then
        record FAIL "profile one step batch $B" "no Tiny Shakespeare at $SHAKES"; continue
    fi
    sampled "profile_b$B" run_capture "$EX/gpu_profile" --data "$SHAKES" --device cuda --batch "$B" --warmup 5 --steps 20 --profile
    echo "$out"
    line="$(echo "$out" | grep -E '^PROFILE ' | tail -1)"
    ops="$(echo "$out" | grep -E '^PROFILE_OPS ' | tail -1)"
    lau="$(echo "$out" | grep -E '^PROFILE_LAUNCHES ' | tail -1)"
    pl() { echo "$lau" | tr ' ' '\n' | sed -n "s/^$1=//p"; }
    pf() { echo "$line" | tr ' ' '\n' | sed -n "s/^$1=//p"; }
    po() { echo "$ops" | tr ' ' '\n' | sed -n "s/^$1=//p"; }
    if [ $rc -ne 0 ] || [ -z "$line" ]; then
        record FAIL "profile one step batch $B" "exit $rc"
    elif [ -z "$ops" ]; then
        record FAIL "profile one step batch $B" "no PROFILE_OPS line"
    elif [ "$(po batch)" != "$B" ]; then
        record FAIL "profile one step batch $B" "PROFILE_OPS is for batch $(po batch)"
    elif [ "$(po launches)" != "$(po attributed)" ]; then
        record FAIL "profile one step batch $B" "per-op groups sum to $(po attributed) launches/step, counter says $(po launches)"
    elif [ -z "$lau" ]; then
        record FAIL "profile one step batch $B" "no PROFILE_LAUNCHES line"
    elif [ "$(pl launches)" != "$(pl attributed)" ]; then
        record FAIL "profile one step batch $B" "launch groups hold $(pl attributed) launches/step, counter says $(pl launches)"
    else
        record PASS "profile one step batch $B" "$(pf step_ms) ms/step; $(pf launches) launches, $(pf cublas) cuBLAS, $(pf alloc) cuMemAlloc, $(pf free) cuMemFree, $(pf h2d)+$(pf d2h) H2D+D2H copies, $(pf syncs) syncs; top ms $(po top_ms | cut -d, -f1-3); peak $(pl peak_gbs) GB/s"
    fi
done

# ── 9. Batch sweep: fixed per-step cost or per-token cost? ────────────
section "Batch sweep: tokens/s at batch 16, 64, 256 (seq 128), FERRUM and PyTorch"
# step time = fixed + per_token * tokens. A gap that shrinks as the batch
# grows is a fixed per-step cost; one that stays is a per-token cost.
SWEEP=()   # "batch|ferrum_tps|ferrum_ms|torch_tps|torch_ms"
if [ "$BUILT" != 1 ] || [ "$SHAKES_OK" != 1 ]; then
    record SKIP "batch sweep" "build failed or no Tiny Shakespeare"
else
    sweep_ok=1
    for B in 16 64 256; do
        sampled "sweep_ferrum_b$B" run_capture "$EX/gpu_profile" --data "$SHAKES" --device cuda --batch "$B" --warmup 5 --steps 20 --no-ops
        echo "$out" | grep -E '^(step time|PROFILE )'
        fl="$(echo "$out" | grep -E '^PROFILE ' | tail -1)"
        [ $rc -eq 0 ] && [ -n "$fl" ] || { echo "FERRUM batch $B: exit $rc"; sweep_ok=0; }
        ftps="$(echo "$fl" | tr ' ' '\n' | sed -n 's/^tokens_per_sec=//p')"
        fms="$(echo "$fl" | tr ' ' '\n' | sed -n 's/^step_ms=//p')"
        ttps=""; tms=""
        if [ -n "$PY" ] && "$PY" -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)' 2>/dev/null; then
            sampled "sweep_pytorch_b$B" run_capture "$PY" ferrum-examples/examples/train_shakespeare.py --data "$SHAKES" \
                --out "$REPO/target/sweep_torch_$B" --device cuda --batch "$B" --steps 30 --warmup 5 \
                --eval-every 1000 --eval-batches 1 --sample-len 0
            ttps="$(result_field "$out" tokens_per_sec)"
            [ $rc -eq 0 ] && [ -n "$ttps" ] || { echo "PyTorch batch $B: exit $rc"; echo "$out" | tail -5; sweep_ok=0; }
            [ -n "$ttps" ] && tms="$(awk -v t="$ttps" -v b="$B" 'BEGIN{ if (t>0) printf "%.3f", b*128*1000/t }')"
        else
            sweep_ok=0
        fi
        SWEEP+=("$B|${ftps:-}|${fms:-}|${ttps:-}|${tms:-}")
    done
    echo
    printf '%6s %8s %14s %12s %14s %12s %7s\n' batch tokens ferrum_tok/s ferrum_ms pytorch_tok/s pytorch_ms ratio
    for row in "${SWEEP[@]}"; do
        IFS='|' read -r B ftps fms ttps tms <<<"$row"
        r="-"; [[ "$ftps" =~ ^[0-9.]+$ && "$ttps" =~ ^[0-9.]+$ ]] && r="$(awk -v a="$ftps" -v b="$ttps" 'BEGIN{ if (b>0) printf "%.2f", a/b }')"
        printf '%6s %8s %14s %12s %14s %12s %7s\n' "$B" "$((B * 128))" "${ftps:--}" "${fms:--}" "${ttps:--}" "${tms:--}" "$r"
    done
    # Least-squares fit of step_ms = fixed + per_token * tokens, per framework.
    printf '%s\n' "${SWEEP[@]}" | awk -F'|' '
        function fit(name, col,   i, n, sx, sy, sxx, sxy, x, y, b, a) {
            n = 0; sx = sy = sxx = sxy = 0
            for (i = 1; i <= N; i++) { x = B[i] * 128; y = V[i, col]; if (y == "") continue
                n++; sx += x; sy += y; sxx += x * x; sxy += x * y }
            if (n < 2) { printf "%-8s fit: not enough points\n", name; return }
            b = (n * sxy - sx * sy) / (n * sxx - sx * sx); a = (sy - b * sx) / n
            printf "%-8s step_ms = %.3f fixed + %.5f per token (%.2f us/token)\n", name, a, b, b * 1000
        }
        { N++; B[N] = $1; V[N, 3] = $3; V[N, 5] = $5 }
        END { fit("FERRUM", 3); fit("PyTorch", 5) }'
    if [ "$sweep_ok" = 1 ]; then
        record PASS "batch sweep" "$(for row in "${SWEEP[@]}"; do IFS='|' read -r B f _ t _ <<<"$row"; printf 'b%s %s/%s ' "$B" "$f" "$t"; done)tok/s FERRUM/PyTorch"
    else
        record FAIL "batch sweep" "a run failed; see the section above"
    fi
fi
gpu_clocks benchmarks_end

# ── 10. CIFAR-10 on GPU (FERRUM_SKIP_CIFAR=1 turns it off) ────────────
section "CIFAR-10 short run on GPU"
if [ "${FERRUM_SKIP_CIFAR:-0}" = 1 ]; then
    record OFF "CIFAR-10 on GPU" "FERRUM_SKIP_CIFAR=1"
else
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
    curl -fsSL -C - --retry 3 -o "$REPO/data/cifar-10-binary.tar.gz" \
        https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz \
        && tar xzf "$REPO/data/cifar-10-binary.tar.gz" -C "$REPO/data"
fi
if [ "$BUILT" != 1 ]; then
    record SKIP "CIFAR-10 on GPU" "build failed"
elif ! cifar_ok "$CIFAR_DIR"; then
    if [ -n "$CIFAR_ARG" ]; then why="no dataset at $CIFAR_ARG"; else why="dataset download failed"; fi
    record FAIL "CIFAR-10 on GPU" "$why"
else
    run_capture env CIFAR10_DEVICE=cuda CIFAR10_DIR="$CIFAR_DIR" CIFAR10_TRAIN=5000 CIFAR10_TEST=1000 \
        CIFAR10_EPOCHS=3 CIFAR10_MIN_ACC=0.25 "$EX/cifar10"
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
fi   # FERRUM_SKIP_CIFAR


summary
exit $?
