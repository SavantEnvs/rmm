#!/usr/bin/env bash
# Image-build-time only (run as root by mayhem/Dockerfile, online): fetch rmm's pinned dependencies
# into /opt/toolchains/deps (SPEC §6.2 item 19). URLs + sha256 come from Dockerfile ARGs. build.sh
# never runs this; it only reads the result, so the PATCH-tier re-run stays offline.
set -euxo pipefail
D=/opt/toolchains/deps
W=$(mktemp -d)
cd "$W"
fetch() { curl -fsSL --retry 3 -o "$1" "$2" && echo "$3  $1" | sha256sum -c -; }

# CUDA runtime headers + static cudart (headers' crt/ subdir ships in the nvcc wheel).
fetch rt.whl "$CUDA_RT_URL" "$CUDA_RT_SHA256"
fetch nvcc.whl "$CUDA_NVCC_URL" "$CUDA_NVCC_SHA256"
C=$D/cuda-12.9
mkdir -p "$C/include" "$C/lib"
unzip -q rt.whl 'nvidia/cuda_runtime/*' -d rt
unzip -q nvcc.whl 'nvidia/cuda_nvcc/include/*' -d nvcc
cp -r nvcc/nvidia/cuda_nvcc/include/. "$C/include/"
cp -r rt/nvidia/cuda_runtime/include/. "$C/include/"
cp rt/nvidia/cuda_runtime/lib/libcudart_static.a rt/nvidia/cuda_runtime/lib/libculibos.a "$C/lib/"

# Source dependencies, at the exact revisions rapids-cmake pins for rmm 27.02.
for n in cccl-3.7.0:CCCL nvtx3-3.2.0:NVTX rapids_logger-0.3.0:RLOG spdlog-1.14.1:SPDLOG googletest-1.16.0:GTEST; do
  dir=${n%%:*}; v=${n##*:}
  url_var=${v}_URL; sha_var=${v}_SHA256
  fetch "$dir.tgz" "${!url_var}" "${!sha_var}"
  mkdir -p "$D/$dir/src"
  tar -xzf "$dir.tgz" --strip-components=1 -C "$D/$dir/src"
done

# rapids_logger: built once, uninstrumented, static, with spdlog header-only on std::format
# (rapids-logger's own CMake builds spdlog with SPDLOG_USE_STD_FORMAT ON).
R=$D/rapids_logger-0.3.0
mkdir -p "$R/lib" "$R/include"
cp -r "$R/src/include/." "$R/include/"
clang++ -std=c++20 -O2 -g -gdwarf-3 -fPIC -DSPDLOG_HEADER_ONLY -DSPDLOG_USE_STD_FORMAT \
  -I"$R/src/include" -I"$D/spdlog-1.14.1/src/include" -c "$R/src/src/logger.cpp" -o "$W/logger.o"
ar rcs "$R/lib/librapids_logger.a" "$W/logger.o"

# GoogleTest + GoogleMock (for upstream's cpp/tests): static libs built once with normal flags.
G=$D/googletest-1.16.0
mkdir -p "$G/lib" "$G/include"
cp -r "$G/src/googletest/include/." "$G/src/googlemock/include/." "$G/include/"
for m in googletest/src/gtest-all googletest/src/gtest_main googlemock/src/gmock-all; do
  clang++ -std=c++20 -O2 -g -gdwarf-3 -fPIC -I"$G/src/googletest/include" -I"$G/src/googletest" \
    -I"$G/src/googlemock/include" -I"$G/src/googlemock" -c "$G/src/$m.cc" -o "$W/$(basename $m).o"
done
ar rcs "$G/lib/libgtest.a" "$W/gtest-all.o"
ar rcs "$G/lib/libgtest_main.a" "$W/gtest_main.o"
ar rcs "$G/lib/libgmock.a" "$W/gmock-all.o"

cd /
rm -rf "$W"
chmod -R a+rX "$D"
