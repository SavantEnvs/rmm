#!/usr/bin/env bash
#
# mayhem/build.sh — build this repo's fuzz harness(es). EDIT per repo.
#
# Runs inside the commit image (mayhem/Dockerfile) as `mayhem` in /mayhem. The base image
# (ghcr.io/savantenvs/base) already exports the build contract — use these, don't redefine:
#   CC, CXX             stock clang / clang++
#   LIB_FUZZING_ENGINE  -fsanitize=fuzzer   (link into each harness that has a LLVMFuzzer entry)
#   SANITIZER_FLAGS     -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer
#                       (ASan + UBSan, both set to HALT — so Mayhem catches memory AND UB defects)
#   DEBUG_FLAGS         -g -gdwarf-3   (DWARF debug info — always on for fuzz/standalone builds,
#                       independent of the sanitizer off-switch; DWARF version must be < 4)
#   RUST_DEBUG_FLAGS    -C debuginfo=2 -C force-frame-pointers=yes -C llvm-args=-gdwarf-3
#                       (thread through RUSTFLAGS on every cargo-fuzz build)
#   GO_DEBUG_FLAGS      -gcflags=all=-N -l
#                       (thread through go build / go-fuzz-build so the linked ELF keeps symbols)
#   SRC                 /mayhem (the repo source)
#
# Contract: build EVERYTHING here — one runnable binary per fuzz harness, AND the project's test
# suite (so mayhem/test.sh only has to RUN it, never compile). Keep it ADDITIVE (build upstream as
# upstream documents; don't edit upstream files). IMPORTANT: build the PROJECT ITSELF with
# $SANITIZER_FLAGS and $DEBUG_FLAGS (not just the harness) so the fuzzed code is instrumented
# AND carries DWARF < 4 symbols — otherwise ASan/UBSan only see the harness, not the library
# you're trying to find bugs in, and backtraces won't resolve project source lines. Build the TEST
# suite with the project's NORMAL flags (a clean, independent build) so test.sh stays an honest
# functional oracle and won't false-fail on benign UB. Leave the test binary/runner where test.sh
# expects it.
set -euo pipefail

# clang rejects SOURCE_DATE_EPOCH='' (empty) — it must be unset or a valid integer.
[ -n "${SOURCE_DATE_EPOCH:-}" ] || unset SOURCE_DATE_EPOCH

# Build knobs come from the ENVIRONMENT (overridable), with sane defaults — no if-statements,
# just parameter-expansion fallbacks. Default sanitizers are the base's ASan+UBSan (halting); override
# per build via the Dockerfile's `--build-arg SANITIZER_FLAGS="..."`.
# NB: SANITIZER_FLAGS uses `=` (no colon) on purpose — `=` only fills when the var is UNSET, so an
# explicit EMPTY value (`--build-arg SANITIZER_FLAGS=`) is honored and builds with NO sanitizers
# (useful when you want the program's natural crash / full backtrace, not an ASan report). The other
# knobs use `:=` (default on empty too). MAYHEM_JOBS sets build parallelism (falls back to nproc).
: "${SANITIZER_FLAGS=-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer}"
# DEBUG_FLAGS carries DWARF debug info INDEPENDENTLY of the sanitizer off-switch (so an empty
# SANITIZER_FLAGS still yields DWARF symbols). DWARF MUST be < 4 (Mayhem triage can't read >=4); clang-19's
# plain `-g` emits DWARF-5, so `-gdwarf-3` is explicit. Apply $DEBUG_FLAGS to the fuzz/harness/standalone
# builds (NOT the test/oracle build). Rust/Go carry the same intent via their language flags below.
: "${DEBUG_FLAGS:=-g -gdwarf-3}"
: "${RUST_DEBUG_FLAGS:=-C debuginfo=2 -C force-frame-pointers=yes -C llvm-args=-gdwarf-3}"
: "${GO_DEBUG_FLAGS:=-gcflags=all=-N -l}"
: "${CC:=clang}" ; : "${CXX:=clang++}" ; : "${LIB_FUZZING_ENGINE:=-fsanitize=fuzzer}"
: "${MAYHEM_JOBS:=$(nproc)}"
# COVERAGE_FLAGS: empty by default → no effect on the normal oracle build. Set it via the Dockerfile's
# `--build-arg COVERAGE_FLAGS="-fprofile-instr-generate -fcoverage-mapping"` to instrument the TEST
# build for source-coverage measurement (how much of the project the test suite actually exercises —
# a quality signal for the oracle; complements the anti-reward-hack sabotage check). APPEND it to the
# test build's compile+link flags in step 3 (NOT the fuzz build); after `test.sh` runs, merge with
# `llvm-profdata` and report with `llvm-cov`. Empty value is honored (`=`, not `:=`).
: "${COVERAGE_FLAGS=}"
export SANITIZER_FLAGS DEBUG_FLAGS RUST_DEBUG_FLAGS GO_DEBUG_FLAGS CC CXX LIB_FUZZING_ENGINE MAYHEM_JOBS COVERAGE_FLAGS

cd "$SRC"

# rmm is built WITHOUT its CMake: upstream's CMakeLists needs CMake >= 4.3 and downloads an unpinned
# rapids-cmake plus CPM deps at configure time. mayhem/Dockerfile caches the exact dependency
# revisions under /opt/toolchains/deps; here we compile rmm's own sources (cpp/src, the same list
# upstream's add_library(rmm ...) uses) against them, fully offline.
DEPS=/opt/toolchains/deps
CUDA=$DEPS/cuda-12.9
CCCL=$DEPS/cccl-3.7.0/src
RLOG=$DEPS/rapids_logger-0.3.0
B="$SRC/build/mayhem"          # build/ is gitignored upstream -> removed by `git clean -ffdX`
mkdir -p "$B/include/rmm" "$B/fuzz" "$B/test"

# Headers upstream's CMake would generate (rapids_cmake_write_version_file, create_logger_macros).
IFS=. read -r VMAJ VMIN VPAT < <(head -1 "$SRC/VERSION")
cat > "$B/include/rmm/version_config.hpp.new" <<EOF2
#pragma once
#define RMM_VERSION_MAJOR $((10#$VMAJ))
#define RMM_VERSION_MINOR $((10#$VMIN))
#define RMM_VERSION_PATCH $((10#$VPAT))
EOF2
sed -e 's/@_RAPIDS_LOGGER_MACRO_PREFIX@/RMM/g' -e 's/@_RAPIDS_LOGGER_DEFAULT_LOGGER@/rmm::default_logger()/g' \
  "$RLOG/src/cmake/logger_macros.hpp.in" > "$B/include/rmm/logger_macros.hpp.new"
for h in version_config logger_macros; do
  cmp -s "$B/include/rmm/$h.hpp.new" "$B/include/rmm/$h.hpp" && rm -f "$B/include/rmm/$h.hpp.new" \
    || mv "$B/include/rmm/$h.hpp.new" "$B/include/rmm/$h.hpp"
done

INC=(-I"$SRC/cpp/include" -I"$SRC/cpp" -I"$B/include" -isystem "$CUDA/include"
     -isystem "$CCCL/libcudacxx/include" -isystem "$CCCL/thrust" -isystem "$CCCL/cub"
     -isystem "$RLOG/include" -isystem "$DEPS/nvtx3-3.2.0/src/c/include")
DEFS=(-DTHRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_CPP -DRMM_LOGGING_LEVEL=INFO)
SRCS=$(cd "$SRC/cpp" && ls src/*.cpp src/mr/*.cpp src/mr/detail/*.cpp)
LINK_LIBS=("$RLOG/lib/librapids_logger.a" -ldl -lpthread -lrt)

# compile_lib <outdir> <flags...>: every rmm TU -> <outdir>/librmm.a
compile_lib() {
  local out="$1"; shift
  printf '%s\n' $SRCS | xargs -P "$MAYHEM_JOBS" -I{} sh -c \
    'o="$0/$(echo "{}" | tr / _).o"; exec "$@" -c "'"$SRC"'/cpp/{}" -o "$o"' "$out" \
    "$CXX" -std=c++20 -fPIC "$@" "${DEFS[@]}" "${INC[@]}"
  rm -f "$out/librmm.a"
  ar rcs "$out/librmm.a" "$out"/src_*.o
}

# The host has no GPU / CUDA driver. mayhem/cuda_host_stub.cpp is a host-only CUDA runtime: the
# stream/event calls the stream-ordered resources make on the default stream succeed, every device
# allocation API reports cudaErrorNoDevice. It replaces libcudart, so rmm's RMM_ASSERT_CUDA_SUCCESS
# asserts stay active (no -DNDEBUG).

# 1) rmm itself, instrumented (ASan+UBSan halting, DWARF 3).
# -fsanitize=fuzzer-no-link: SanitizerCoverage on rmm and the harness objects, so libFuzzer and
# Mayhem see edges inside the library (SANITIZER_FLAGS carries only ASan+UBSan).
FUZZ_FLAGS=(-O1 -fsanitize=fuzzer-no-link $SANITIZER_FLAGS $DEBUG_FLAGS)
compile_lib "$B/fuzz" "${FUZZ_FLAGS[@]}"
"$CXX" -std=c++20 "${FUZZ_FLAGS[@]}" "${INC[@]}" -c "$SRC/mayhem/cuda_host_stub.cpp" -o "$B/fuzz/cuda_host_stub.o"
"$CXX" "${FUZZ_FLAGS[@]}" -c "$SRC/mayhem/lsan_off.cc" -o "$B/fuzz/lsan_off.o"
"$CXX" -std=c++20 "${FUZZ_FLAGS[@]}" "${DEFS[@]}" "${INC[@]}" -c "$SRC/mayhem/harnesses/log_reader.cpp" -o "$B/fuzz/log_reader.o"
"$CC" "${FUZZ_FLAGS[@]}" -c "$STANDALONE_FUZZ_MAIN" -o "$B/fuzz/standalone_main.o"

# 2) Harnesses: libFuzzer binary + run-once standalone reproducer each.
for h in fuzz_replay_log fuzz_pool fuzz_binning fuzz_adaptors; do
  "$CXX" -std=c++20 "${FUZZ_FLAGS[@]}" "${DEFS[@]}" "${INC[@]}" -c "$SRC/mayhem/harnesses/$h.cpp" -o "$B/fuzz/$h.o"
  "$CXX" "${FUZZ_FLAGS[@]}" $LIB_FUZZING_ENGINE "$B/fuzz/$h.o" "$B/fuzz/log_reader.o" "$B/fuzz/librmm.a" \
    "$B/fuzz/cuda_host_stub.o" "$B/fuzz/lsan_off.o" "${LINK_LIBS[@]}" -o "$SRC/$h"
  "$CXX" "${FUZZ_FLAGS[@]}" "$B/fuzz/standalone_main.o" "$B/fuzz/$h.o" "$B/fuzz/log_reader.o" "$B/fuzz/librmm.a" \
    "$B/fuzz/cuda_host_stub.o" "$B/fuzz/lsan_off.o" "${LINK_LIBS[@]}" -o "$SRC/$h-standalone"
done

# 3) Functional oracle (mayhem/selftest.cpp), against an rmm built with NORMAL flags.
compile_lib "$B/test" -O2 $COVERAGE_FLAGS
"$CXX" -std=c++20 -O2 $COVERAGE_FLAGS "${DEFS[@]}" "${INC[@]}" -c "$SRC/mayhem/cuda_host_stub.cpp" -o "$B/test/cuda_host_stub.o"
"$CXX" -std=c++20 -O2 $COVERAGE_FLAGS "${DEFS[@]}" "${INC[@]}" "$SRC/mayhem/selftest.cpp" "$SRC/mayhem/harnesses/log_reader.cpp" \
  "$B/test/librmm.a" "$B/test/cuda_host_stub.o" "${LINK_LIBS[@]}" -o "$B/rmm_selftest"

# 4) rmm's own GoogleTest suite (cpp/tests), same flags and library as the oracle build in 3). These
# are the upstream test binaries (names from cpp/tests/CMakeLists.txt) whose cases can run on the host
# stub; mayhem/test.sh runs them and mayhem/gtest-exclude.txt lists, with a reason, the cases in them
# that need real device memory. The other binaries are device-only: every case allocates device or
# managed memory (arena, cuda/managed/pinned resources, device containers, LOGGER_TEST,
# BINNING_MR_TEST), needs the CUDA driver, or is a .cu source that needs nvcc. GoogleTest is prebuilt under /opt/toolchains/deps.
GT=$DEPS/googletest-1.16.0
mkdir -p "$B/gtests"
GTESTS="PROCESS_IS_EXITING_TEST:process_is_exiting_tests.cpp
ERROR_MACROS_TEST:error_macros_tests.cpp
CUDA_STREAM_TEST:cuda_stream_tests.cpp,cuda_stream_pool_tests.cpp
ADAPTOR_TEST:mr/adaptor_tests.cpp
ALIGNED_TEST:mr/aligned_mr_tests.cpp
CALLBACK_MR_TEST:mr/callback_mr_tests.cpp
CCCL_ADAPTOR_TEST:mr/cccl_adaptor_tests.cpp
FAILURE_CALLBACK_TEST:mr/failure_callback_mr_tests.cpp
LIMITING_TEST:mr/limiting_mr_tests.cpp
PINNED_HOST_POOL_MR_TEST:mr/pinned_host_pool_mr_tests.cpp
POLYMORPHIC_ALLOCATOR_TEST:mr/polymorphic_allocator_tests.cpp
POOL_MR_TEST:mr/pool_mr_tests.cpp
RESOURCE_REF_CONVERSION_TEST:mr/resource_ref_conversion_tests.cpp
STATISTICS_TEST:mr/statistics_mr_tests.cpp
STREAM_ADAPTOR_TEST:mr/stream_allocator_adaptor_tests.cpp
SYSTEM_MR_REF_TEST:mr/mr_ref_system_tests.cpp
TRACKING_TEST:mr/tracking_mr_tests.cpp"
GT_FLAGS=(-std=c++20 -O2 $COVERAGE_FLAGS "${DEFS[@]}" -DRMM_LOG_ACTIVE_LEVEL=RAPIDS_LOGGER_LOG_LEVEL_INFO
          "${INC[@]}" -isystem "$GT/include")
GT_LIBS=("$B/test/librmm.a" "$B/test/cuda_host_stub.o" "$GT/lib/libgmock.a" "$GT/lib/libgtest_main.a"
         "$GT/lib/libgtest.a" "${LINK_LIBS[@]}")
export SRC B
# Each line <name>:<src,src...> -> $B/gtests/<name>, linked as: compiler flags, sources, libraries.
printf '%s\n' $GTESTS | xargs -P "$MAYHEM_JOBS" -I{} bash -c 'set -e; n="${1%%:*}"; IFS=, read -ra fs <<< "${1#*:}"; shift
  cmd=(); while [ "$1" != "--" ]; do cmd+=("$1"); shift; done; shift
  for f in "${fs[@]}"; do cmd+=("$SRC/cpp/tests/$f"); done
  exec "${cmd[@]}" "$@" -o "$B/gtests/$n"' _ {} "$CXX" "${GT_FLAGS[@]}" -- "${GT_LIBS[@]}"
# The standalone shutdown check (no gtest; its exit code is the result, as in upstream's CTest).
"$CXX" "${GT_FLAGS[@]}" "$SRC/cpp/tests/process_is_exiting_shutdown_test.cpp" "$B/test/librmm.a" \
  "$B/test/cuda_host_stub.o" "${LINK_LIBS[@]}" -o "$B/gtests/PROCESS_IS_EXITING_SHUTDOWN_TEST"
