#!/usr/bin/env bash
#
# mayhem/test.sh — RUN this repo's OWN functional test suite (already built by mayhem/build.sh).
# exit 0 = pass. EDIT per repo. PATCH-grade oracle: after an agent patches the source, the grader
# rebuilds (build.sh) then runs this. DELETE this file if the repo has no meaningful tests.
#
# IMPORTANT:
#  * Must assert BEHAVIOR/OUTPUT, not just exit status. The oracle has to check asserted values /
#    golden-output diffs / known-answer results — so a PATCH that "fixes" a bug by making the program
#    exit(0) (or any no-op) FAILS here. Running inputs and checking only "exit 0 / didn't crash" is
#    NOT a functional test (it's trivially reward-hackable) — use the project's real assertion suite.
#  * Do NOT build here — mayhem/build.sh already compiled the test suite (with the project's normal
#    flags). This script only RUNS the pre-built tests and reports counts. If the test runner is
#    missing, that's a build.sh bug — fail loudly rather than silently rebuilding.
#  * REQUIRED OUTPUT — a CTRF (https://ctrf.io) summary so Mayhem/the PATCH grader reads the counts:
#      - writes a CTRF JSON report to ${CTRF_REPORT:-$SRC/ctrf-report.json}, and
#      - prints a one-line `CTRF {...}` marker to stdout (same JSON, compact).
#    Only `results.summary` (with tests/passed/failed/pending/skipped/other) is required.
#    Use the emit_ctrf helper below; it computes tests = passed+failed+skipped and sets the exit
#    code (0 iff failed==0). Map your framework's output to passed/failed/skipped.
set -uo pipefail
[ -n "${SOURCE_DATE_EPOCH:-}" ] || unset SOURCE_DATE_EPOCH
: "${MAYHEM_JOBS:=$(nproc)}"   # build parallelism; env-overridable, falls back to nproc (use -j"$MAYHEM_JOBS")
cd "$SRC"

# emit_ctrf <tool> <passed> <failed> [skipped] [pending] [other]
# Writes a CTRF report (file + stdout `CTRF {...}` marker) and returns non-zero iff failed>0.
emit_ctrf() {
  local tool="$1" passed="$2" failed="$3" skipped="${4:-0}" pending="${5:-0}" other="${6:-0}"
  local tests=$(( passed + failed + skipped + pending + other ))
  cat > "${CTRF_REPORT:-$SRC/ctrf-report.json}" <<JSON
{
  "results": {
    "tool": { "name": "$tool" },
    "summary": {
      "tests": $tests,
      "passed": $passed,
      "failed": $failed,
      "pending": $pending,
      "skipped": $skipped,
      "other": $other
    }
  }
}
JSON
  printf 'CTRF {"results":{"tool":{"name":"%s"},"summary":{"tests":%d,"passed":%d,"failed":%d,"pending":%d,"skipped":%d,"other":%d}}}\n' \
    "$tool" "$tests" "$passed" "$failed" "$pending" "$skipped" "$other"
  [ "$failed" -eq 0 ]
}

# 1) rmm's own GoogleTest suite (cpp/tests), built by build.sh step 4 against the host CUDA stub. Each
# binary runs with a --gtest_filter that leaves out only the cases mayhem/gtest-exclude.txt lists (each
# with its reason: they need real device memory, pinned memory or the CUDA driver). Counts come from
# gtest's own summary lines; a binary that crashes or prints no summary counts as a failure.
GT_DIR="$SRC/build/mayhem/gtests"
EXCLUDE="$SRC/mayhem/gtest-exclude.txt"
GTESTS="PROCESS_IS_EXITING_TEST ERROR_MACROS_TEST CUDA_STREAM_TEST ADAPTOR_TEST ALIGNED_TEST
CALLBACK_MR_TEST CCCL_ADAPTOR_TEST FAILURE_CALLBACK_TEST LIMITING_TEST PINNED_HOST_POOL_MR_TEST
POLYMORPHIC_ALLOCATOR_TEST POOL_MR_TEST RESOURCE_REF_CONVERSION_TEST STATISTICS_TEST STREAM_ADAPTOR_TEST
SYSTEM_MR_REF_TEST TRACKING_TEST"
passed=0; failed=0; skipped=0
[ -f "$EXCLUDE" ] || { echo "missing $EXCLUDE" >&2; failed=$((failed + 1)); }
for t in $GTESTS; do
  bin="$GT_DIR/$t"
  if [ ! -x "$bin" ]; then
    echo "missing $bin — run mayhem/build.sh first" >&2; failed=$((failed + 1)); continue
  fi
  neg=$(awk -v b="$t" '$1 == b { printf "%s%s", sep, $2; sep = ":" }' "$EXCLUDE" 2>/dev/null)
  out=$(cd "${TMPDIR:-/tmp}" && "$bin" --gtest_color=no ${neg:+--gtest_filter="-$neg"} 2>&1); rc=$?
  printf '%s\n' "$out" | grep -E '^\[ +(OK|FAILED|SKIPPED|PASSED) +\]|^\[=+\]' | sed "s/^/$t: /"
  p=$(printf '%s\n' "$out" | sed -n 's/^\[  PASSED  \] \([0-9]*\) tests*\..*/\1/p' | tail -1)
  f=$(printf '%s\n' "$out" | sed -n 's/^\[  FAILED  \] \([0-9]*\) tests*, listed below:.*/\1/p' | tail -1)
  k=$(printf '%s\n' "$out" | sed -n 's/^\[  SKIPPED \] \([0-9]*\) tests*, listed below:.*/\1/p' | tail -1)
  ran=$(printf '%s\n' "$out" | sed -n 's/^\[==========\] \([0-9]*\) tests* from .* ran\..*/\1/p' | tail -1)
  p=${p:-0}; f=${f:-0}; k=${k:-0}
  # No summary (crash / neutered binary), nothing run, or a non-zero exit without a counted failure.
  if [ -z "$ran" ] || [ "$ran" -eq 0 ] || [ "$ran" -ne $((p + f + k)) ]; then
    echo "$t: no complete gtest summary (rc=$rc)" >&2; f=$((f + 1))
  elif [ "$rc" -ne 0 ] && [ "$f" -eq 0 ]; then
    echo "$t: exited $rc with no failed test" >&2; f=1
  fi
  passed=$((passed + p)); failed=$((failed + f)); skipped=$((skipped + k))
done
# Upstream's standalone shutdown check (no gtest): as in upstream's CTest, its exit code is the result.
if out=$(cd "${TMPDIR:-/tmp}" && "$GT_DIR/PROCESS_IS_EXITING_SHUTDOWN_TEST" 2>&1); then
  echo "PROCESS_IS_EXITING_SHUTDOWN_TEST: OK"; passed=$((passed + 1))
else
  printf '%s\n' "$out"; echo "PROCESS_IS_EXITING_SHUTDOWN_TEST: FAILED" >&2; failed=$((failed + 1))
fi

# 2) Supplement: mayhem/selftest.cpp, known-answer tests for code upstream's suite only reaches with a
# GPU (the log CSV parser, pool / binning / fixed_size over a host upstream, the adaptors' accounting).
RUNNER="$SRC/build/mayhem/rmm_selftest"
if [ ! -x "$RUNNER" ]; then
  echo "missing $RUNNER — run mayhem/build.sh first" >&2
  failed=$((failed + 1))
else
  out=$(cd "${TMPDIR:-/tmp}" && "$RUNNER" 2>&1); rc=$?
  printf '%s\n' "$out"
  sp=$(printf '%s\n' "$out" | grep -c '^PASS ' || true)
  sf=$(printf '%s\n' "$out" | grep -c '^FAIL ' || true)
  # A run that printed no SUMMARY line (crashed, exited early, neutered) is a failure.
  summary=$(printf '%s\n' "$out" | sed -n 's/^SUMMARY \([0-9]*\) \([0-9]*\)$/\1 \2/p')
  if [ -z "$summary" ] || [ "$summary" != "$sp $sf" ] || [ "$sp" -eq 0 ]; then
    sf=$((sf + 1))
  elif [ "$rc" -ne 0 ] && [ "$sf" -eq 0 ]; then
    sf=1
  fi
  passed=$((passed + sp)); failed=$((failed + sf))
fi
echo "gtest+selftest: passed=$passed failed=$failed skipped=$skipped"
emit_ctrf "gtest" "$passed" "$failed" "$skipped"
