#!/usr/bin/env bash
# Search-space study on designs with loop permutation (opt5): tree-first model without (q2) and with (q3) partial accumulators.
D=/home/gaeunchae/Stream-HLS/experiments/compiler_gaps/recii
R=/home/gaeunchae/Stream-HLS/experiments/compiler_gaps/repro/repro_all.py
B=$D/bin-frozen-1129p
PY=/home/gaeunchae/.conda/envs/streamhls/bin/python
for sel in polybench/streamhls transformers/opt5/FeedForward; do
  $PY $R --jobs 1 --only $sel --bin $B --legacy-nonpoly --env STREAMHLS_RECII=2 --out $D/q2 2>&1 | tee -a $D/q2.log
  $PY $R --jobs 1 --only $sel --bin $B --legacy-nonpoly --env STREAMHLS_RECII=2 --env STREAMHLS_RECII_P=1 --out $D/q3 2>&1 | tee -a $D/q3.log
done
echo Q_DONE >> $D/q3.log
