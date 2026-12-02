#!/usr/bin/env bash
# Optimistic partial-accumulator model (no reduction-tree term, STREAMHLS_RECII_PLVL=0): which designs could use P.
D=/home/gaeunchae/Stream-HLS/experiments/compiler_gaps/recii
R=/home/gaeunchae/Stream-HLS/experiments/compiler_gaps/repro/repro_all.py
B=$D/bin-frozen-1130g
PY=/home/gaeunchae/.conda/envs/streamhls/bin/python
CAL=$D/autocal/cache/recii_2025.1_xcu55c-fsvh2892-2L-e_3.33ns_30cfac.json
for sel in polybench/streamhls transformers/opt5/FeedForward; do
  $PY $R --jobs 2 --only $sel --bin $B --legacy-auto --pipe-extra tree-first=1 --env STREAMHLS_RECII=2 --env STREAMHLS_RECII_P=1 \
    --env STREAMHLS_RECII_CALIB=$CAL --env STREAMHLS_RECII_PLVL=0 --out $D/q3opt 2>&1 | tee -a $D/q3opt.log
done
echo QC_DONE >> $D/q3opt.log
