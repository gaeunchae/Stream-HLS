#!/usr/bin/env bash
# Calibrated (q3c4) and optimistic (q3opt2) partial-accumulator studies with bin-frozen-1130h
# (padded trip kk*P in the time equations; 1130f/g made every padded P infeasible).
D=/home/gaeunchae/Stream-HLS/experiments/compiler_gaps/recii
R=/home/gaeunchae/Stream-HLS/experiments/compiler_gaps/repro/repro_all.py
B=$D/bin-frozen-1130h
PY=/home/gaeunchae/.conda/envs/streamhls/bin/python
CAL=$D/autocal/cache/recii_2025.1_xcu55c-fsvh2892-2L-e_3.33ns_30cfac.json
for sel in polybench/streamhls transformers/opt5/FeedForward; do
  $PY $R --jobs 2 --only $sel --bin $B --legacy-auto --pipe-extra tree-first=1 --env STREAMHLS_RECII=2 --env STREAMHLS_RECII_P=1 \
    --env STREAMHLS_RECII_CALIB=$CAL --out $D/q3c4 2>&1 | tee -a $D/q3c4.log
done
echo QC_DONE >> $D/q3c4.log
for sel in polybench/streamhls transformers/opt5/FeedForward; do
  $PY $R --jobs 2 --only $sel --bin $B --legacy-auto --pipe-extra tree-first=1 --env STREAMHLS_RECII=2 --env STREAMHLS_RECII_P=1 \
    --env STREAMHLS_RECII_CALIB=$CAL --env STREAMHLS_RECII_PLVL=0 --out $D/q3opt2 2>&1 | tee -a $D/q3opt2.log
done
echo QC_DONE >> $D/q3opt2.log
