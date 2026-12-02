#!/bin/bash
# usage: run.sh <variant_dir> <kernel> <mode> [<mode> ...]
# Runs vitis-run (Vitis HLS 2025.1) for each mode in sequence, logging to
# <variant_dir>/run_<mode>.log. Stops at the first failing mode.
dir=$(readlink -f "$1"); k=$2; shift 2
cd "$dir" || exit 1
export PRJ_PATH="$dir" HR_KERNEL="$k"
for mode in "$@"; do
  export HR_MODE=$mode HR_OUT="$dir/out_$mode.bin"
  start=$(date +%s)
  vitis-run --mode hls --tcl hls.tcl > "run_$mode.log" 2>&1
  rc=$?
  echo "HR_EXIT $rc HR_WALL_S $(( $(date +%s) - start ))" >> "run_$mode.log"
  [ $rc -ne 0 ] && exit $rc
  if [ "$mode" = cosim ] && ! grep -q "C/RTL co-simulation finished: PASS" "run_$mode.log"; then exit 3; fi
done
exit 0
