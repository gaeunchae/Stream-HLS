#!/usr/bin/env bash
# Frozen binary (bin-frozen-1129, source diff alongside). Non-PolyBench designs use the
# artifacts' old DSP accounting (STREAMHLS_DSP_LEGACY=1) so the original model reproduces them.
# r0: original model (mode 0) + solver dumps; r1/r2: score the artifact designs with RecMII
# (mode 1) / tree-first RecMII (mode 2); f1/f2: the optimizer uses mode 1 / mode 2.
set -u
D=/home/gaeunchae/Stream-HLS/experiments/compiler_gaps/recii
R=/home/gaeunchae/Stream-HLS/experiments/compiler_gaps/repro/repro_all.py
B=$D/bin-frozen-1129
PY=/home/gaeunchae/.conda/envs/streamhls/bin/python
$PY $R --jobs 2 --bin $B --legacy-nonpoly --env STREAMHLS_RECII=0 --out $D/r0 2>&1 | tee $D/r0.log
$PY $R --jobs 2 --bin $B --legacy-nonpoly --env STREAMHLS_RECII=1 --fix auto --fixsrc $D/r0 --out $D/r1 2>&1 | tee $D/r1.log
$PY $R --jobs 2 --bin $B --legacy-nonpoly --env STREAMHLS_RECII=2 --fix auto --fixsrc $D/r0 --out $D/r2 2>&1 | tee $D/r2.log
$PY $R --jobs 2 --bin $B --legacy-nonpoly --env STREAMHLS_RECII=1 --out $D/f1 2>&1 | tee $D/f1.log
$PY $R --jobs 2 --bin $B --legacy-nonpoly --env STREAMHLS_RECII=2 --out $D/f2 2>&1 | tee $D/f2.log
echo CHAIN_DONE
