#!/usr/bin/env bash
# One-time recurrence calibration for (Vitis HLS 2025.1, xcu55c, 3.33 ns) with the frozen compiler.
R=/home/gaeunchae/Stream-HLS/experiments/compiler_gaps/recii
python3 /home/gaeunchae/Stream-HLS/tools/streamhls-calibrate/streamhls_calibrate.py \
  --bin $R/bin-frozen-1130k --cache $R/autocal/cache --jobs 3 > $R/autocal/calib_path.txt 2> $R/autocal/calib4.log
echo "rc=$?" >> $R/autocal/calib4.log
echo CALIB_DONE >> $R/autocal/calib4.log
