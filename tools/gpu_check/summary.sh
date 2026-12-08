# Check classification and the RESULT line of colab_gpu_check.sh. Sourced by
# colab_gpu_check.sh and by tools/gpu_check/test_summary.sh, which replays
# saved logs through it.
#
# Statuses: PASS, FAIL, SKIP (should have run and did not), OFF (turned off
# by the user) and NA (not applicable on this GPU: a TF32 matmul on a GPU
# below compute capability 8.0, which has no TF32). NA does not stop a
# "passed" result; SKIP and FAIL do.

# TF32 needs compute capability 8.0 (Ampere).
TF32_MIN_CC="8.0"

# classify_check STATUS NAME CC -> the status to record. A SKIP of a TF32
# matmul check on a GPU with a known compute capability below 8.0 is NA;
# everything else is unchanged.
classify_check() {
    local status="$1" name="$2" cc="${3:-}"
    if [ "$status" = SKIP ] && [[ "$name" =~ ^matmul\ (ferrum|pytorch)\ (tf32|tensor_tf32)$ ]] \
        && [[ "$cc" =~ ^[0-9]+(\.[0-9]+)?$ ]] \
        && awk -v c="$cc" -v m="$TF32_MIN_CC" 'BEGIN{ exit !(c + 0 < m + 0) }'; then
        echo NA
    else
        echo "$status"
    fi
}

# summarize_checks CHECK... (each "STATUS|name|detail") -> prints one line
# per check, the counts and the RESULT line; returns 0 only when nothing
# failed or was skipped and at least one check passed.
summarize_checks() {
    local pass=0 fail=0 skip=0 off=0 na=0 c status name detail
    for c in "$@"; do
        IFS='|' read -r status name detail <<<"$c"
        printf '%-5s %s%s\n' "$status" "$name" "${detail:+  -- $detail}"
        case "$status" in
            PASS) pass=$((pass+1)) ;; FAIL) fail=$((fail+1)) ;; OFF) off=$((off+1)) ;;
            NA) na=$((na+1)) ;; *) skip=$((skip+1)) ;;
        esac
    done
    echo
    echo "passed: $pass   failed: $fail   skipped: $skip   not applicable: $na   turned off: $off"
    if [ "$fail" -eq 0 ] && [ "$skip" -eq 0 ] && [ "$pass" -gt 0 ]; then
        local extra=()
        [ "$na" -gt 0 ] && extra+=("$na not applicable on this GPU")
        [ "$off" -gt 0 ] && extra+=("$off turned off")
        local note=""
        [ ${#extra[@]} -gt 0 ] && note=" ($(IFS=,; echo "${extra[*]}" | sed 's/,/, /g'))"
        if [ "$na" -gt 0 ]; then echo "RESULT: ALL APPLICABLE CHECKS PASSED$note"
        else echo "RESULT: ALL $pass CHECKS PASSED$note"; fi
        return 0
    fi
    echo "RESULT: NOT PASSED ($fail failed, $skip skipped)"
    return 1
}
