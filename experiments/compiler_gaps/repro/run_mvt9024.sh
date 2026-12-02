#!/usr/bin/env bash
# Reproduce FPGA2025 artifact polybench/streamhls/9024_DSPs/opt5/mvt with the artifact's own cmd.sh options.
set -u
R=/home/gaeunchae/Stream-HLS/experiments/compiler_gaps/repro
P=$R/mvt_9024_opt5
SP=/home/gaeunchae/.conda/envs/streamhls/lib/python3.11/site-packages
export PATH=/home/gaeunchae/Stream-HLS/build/bin:$SP/ampl_module_base/bin:$SP/ampl_module_gurobi/bin:$PATH
cd $P
echo "ampl: $(which ampl)  streamhls-opt: $(which streamhls-opt)"
start=$(date +%s.%N)
streamhls-opt $P/mlir/input/mvt.mlir -streamhls-kernel-pipeline="top-func=forward graph-file=$P/mlir/graphs/graph report-file=$P/mlir/intermediates/mvt optimize-schedule=true parallelize-nodes=true combined-optimization=true board-dsps=9024 tiling-limit=16 time-limit-minutes=1 bufferize-func-args=0 optimize-conv-reuse=0 debug-point=14" > $P/mlir/kernel/mvt.mlir
rc=$?
end=$(date +%s.%N)
echo "streamhls-opt rc=$rc  time=$(echo "$end - $start" | bc) s"
streamhls-translate $P/mlir/kernel/mvt.mlir -emit-vivado-hls -o $P/hls/src/mvt.cpp
echo "translate rc=$?"
echo DONE
