#!/usr/bin/env bash
# Replays saved colab_gpu_check.sh logs through tools/gpu_check/summary.sh and
# checks the RESULT line each one gets now.
#
#   bash tools/gpu_check/test_summary.sh            # the fixtures below
#   bash tools/gpu_check/test_summary.sh LOG...     # print what LOGs get now
#
# A log's checks are its ">>> STATUS: name (detail)" lines; its compute
# capability comes from the nvidia-smi "name, memory.total [MiB], compute_cap,
# driver_version" line. Each check goes through classify_check, as in a live
# run, then summarize_checks. The fixtures are verbatim excerpts of real logs
# (see their first line); the logs themselves are never modified.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/summary.sh"

# replay LOG -> the RESULT line, with "rc=N" (summarize_checks' status) after it
replay() {
    local log="$1" cc line status name detail checks=()
    cc="$(grep -A1 '^name, memory.total' "$log" | tail -n +2 | head -1 | awk -F', ' '{print $3}')"
    while IFS= read -r line; do
        [[ "$line" =~ ^\>\>\>\ ([A-Z]+):\ (.*)$ ]] || continue
        status="${BASH_REMATCH[1]}"; name="${BASH_REMATCH[2]}"; detail=""
        if [[ "$name" =~ ^([^\(]*[^\( ])\ \((.*)\)$ ]]; then name="${BASH_REMATCH[1]}"; detail="${BASH_REMATCH[2]}"; fi
        checks+=("$(classify_check "$status" "$name" "$cc")|$name|$detail")
    done <"$log"
    local out rc
    out="$(summarize_checks "${checks[@]}")"; rc=$?
    echo "$(echo "$out" | grep '^RESULT:') rc=$rc"
}

if [ $# -gt 0 ]; then
    for log in "$@"; do echo "$log: $(replay "$log")"; done
    exit 0
fi

F="$HERE/fixtures"
fails=0
expect() {  # $1 = log, $2 = expected "RESULT: ... rc=N"
    local got; got="$(replay "$1")"
    if [ "$got" = "$2" ]; then echo "ok    $(basename "$1"): $got"
    else echo "FAIL  $(basename "$1"): got '$got', expected '$2'"; fails=$((fails+1)); fi
}
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT

# T4 (7.5): the three TF32 SKIPs are not applicable, so a5d1eb0 passes.
expect "$F/t4_a5d1eb0.log" "RESULT: ALL APPLICABLE CHECKS PASSED (3 not applicable on this GPU, 1 turned off) rc=0"
# T4 at f39a901: still NOT PASSED for its real failure, with 0 skipped.
expect "$F/t4_f39a901.log" "RESULT: NOT PASSED (1 failed, 0 skipped) rc=1"
# A100 (8.0) and L4 (8.9): unchanged.
expect "$F/a100_bb747d0.log" "RESULT: ALL 16 CHECKS PASSED rc=0"
expect "$F/a100_6be8679_090022Z.log" "RESULT: ALL 17 CHECKS PASSED (1 turned off) rc=0"
expect "$F/a100_6be8679_090518Z.log" "RESULT: ALL 17 CHECKS PASSED (1 turned off) rc=0"
expect "$F/l4_f39a901.log" "RESULT: NOT PASSED (1 failed, 0 skipped) rc=1"
expect "$F/nogpu_c0067d7.log" "RESULT: NOT PASSED (1 failed, 0 skipped) rc=1"

# A TF32 SKIP on a GPU that has TF32 (the A100) is still a skip.
sed 's/^>>> PASS: matmul ferrum tf32 (5 shapes)$/>>> SKIP: matmul ferrum tf32 (not supported on this GPU)/' \
    "$F/a100_bb747d0.log" >"$tmp/a100_tf32_skip.log"
expect "$tmp/a100_tf32_skip.log" "RESULT: NOT PASSED (0 failed, 1 skipped) rc=1"
# On a T4 only TF32 checks become NA: another SKIP still fails the run.
sed 's/^>>> PASS: matmul ferrum f16 (5 shapes)$/>>> SKIP: matmul ferrum f16 (not supported on this GPU)/' \
    "$F/t4_a5d1eb0.log" >"$tmp/t4_f16_skip.log"
expect "$tmp/t4_f16_skip.log" "RESULT: NOT PASSED (0 failed, 1 skipped) rc=1"
# Without a known compute capability a TF32 SKIP stays a SKIP.
grep -v -e '^name, memory' -e '^Tesla T4' "$F/t4_a5d1eb0.log" >"$tmp/t4_no_cc.log"
expect "$tmp/t4_no_cc.log" "RESULT: NOT PASSED (0 failed, 3 skipped) rc=1"
# A failing TF32 check on a T4 is a failure, not NA.
sed 's/^>>> SKIP: matmul ferrum tf32 (not supported on this GPU)$/>>> FAIL: matmul ferrum tf32 (1 of 5 shapes failed)/' \
    "$F/t4_a5d1eb0.log" >"$tmp/t4_tf32_fail.log"
expect "$tmp/t4_tf32_fail.log" "RESULT: NOT PASSED (1 failed, 0 skipped) rc=1"
# No checks at all is not a pass.
printf '# empty\n' >"$tmp/empty.log"
expect "$tmp/empty.log" "RESULT: NOT PASSED (0 failed, 0 skipped) rc=1"

echo
if [ "$fails" -eq 0 ]; then echo "all summary tests passed"; else echo "$fails summary test(s) failed"; exit 1; fi
