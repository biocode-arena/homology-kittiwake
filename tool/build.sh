#!/bin/sh
# Build Kittiwake from source (single C++17 file, no dependencies).
# Two binaries are built: a portable scalar one and an AVX2 one; run.sh picks the
# AVX2 build when its self-test runs on the current CPU.
set -e
cd "$(dirname "$0")"
FLAGS="-O3 -std=c++17 -pthread -fno-math-errno"
g++ $FLAGS -o kittiwake_scalar kittiwake.cpp
g++ $FLAGS -mavx2 -o kittiwake_avx2 kittiwake.cpp 2>/dev/null || rm -f kittiwake_avx2
