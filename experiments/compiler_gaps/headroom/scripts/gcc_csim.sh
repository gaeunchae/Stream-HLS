#!/bin/bash
# Quick software check (not HLS csim): build <variant_dir>/src/<k>.cpp + tb with
# g++ against the Vitis HLS headers, run it, dump outputs to <dir>/out_gcc.bin.
# usage: gcc_csim.sh <variant_dir> <kernel>
dir=$(readlink -f "$1"); k=$2
mkdir -p "$dir/gcc" && cd "$dir/gcc" || exit 1
g++ -O2 -std=c++14 -w -I"$XILINX_HLS/include" -o tb "$dir/src/$k.cpp" "$dir/src/${k}_tb.cpp" || exit 2
ulimit -s unlimited
PRJ_PATH="$dir" HR_OUT="$dir/out_gcc.bin" ./tb > run.log 2>&1; rc=$?
echo "rc=$rc"; tail -2 run.log
