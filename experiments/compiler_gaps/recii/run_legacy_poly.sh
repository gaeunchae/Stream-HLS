#!/usr/bin/env bash
# PolyBench 2560 atax/bicg/gesummv/k3mm/mvt opt3-5 artifacts used the old DSP accounting:
# redo every stage for them with --legacy-auto into *L dirs (analysis prefers *L rows).
D=/home/gaeunchae/Stream-HLS/experiments/compiler_gaps/recii
R=/home/gaeunchae/Stream-HLS/experiments/compiler_gaps/repro/repro_all.py
PY=/home/gaeunchae/.conda/envs/streamhls/bin/python
B=$D/bin-frozen-1129; BP=$D/bin-frozen-1129p
for k in atax bicg gesummv k3mm mvt; do for o in opt3 opt4 opt5; do
  sel=2560_DSPs/$o/$k
  $PY $R --jobs 1 --only $sel --bin $B --legacy-auto --env STREAMHLS_RECII=0 --out $D/r0L
  $PY $R --jobs 1 --only $sel --bin $B --legacy-auto --env STREAMHLS_RECII=1 --fix auto --fixsrc $D/r0L --out $D/r1L
  $PY $R --jobs 1 --only $sel --bin $B --legacy-auto --env STREAMHLS_RECII=2 --fix auto --fixsrc $D/r0L --out $D/r2L
  $PY $R --jobs 1 --only $sel --bin $B --legacy-auto --env STREAMHLS_RECII=1 --out $D/f1L
  $PY $R --jobs 1 --only $sel --bin $B --legacy-auto --env STREAMHLS_RECII=2 --out $D/f2L
  $PY $R --jobs 1 --only $sel --bin $BP --legacy-auto --env STREAMHLS_RECII=2 --out $D/q2L
  $PY $R --jobs 1 --only $sel --bin $BP --legacy-auto --env STREAMHLS_RECII=2 --env STREAMHLS_RECII_P=1 --out $D/q3L
done; done 2>&1 | grep -E '^\[' 
echo LEGACY_DONE
