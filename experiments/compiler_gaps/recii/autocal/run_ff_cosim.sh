#!/usr/bin/env bash
# FeedForward Opt5: fb4 final design + artifact design (base) in Vitis HLS 2025.1.
# g++ check against the artifact (f_setup.py), then "syn cosim" for both on two queue slots.
# Progress: hls/queue.log, hls/<variant>/run_{syn,cosim}.log. Ends with FF_ALL_DONE in autocal/ff_cosim.log.
R=/home/gaeunchae/Stream-HLS/experiments/compiler_gaps/recii
cd "$R" || exit 1
command -v vitis-run >/dev/null || source /tool/Program/Xilinx/2025.1/Vitis/settings64.sh
echo "$(date '+%F %T') f_setup start"
python3 hls/f_setup.py --stage fbfinal4 --enqueue 'syn cosim' transformers/opt5/FeedForward
grep -q '^transformers_opt5_FeedForward' hls/queue.txt 2>/dev/null || { echo "$(date '+%F %T') nothing queued (g++ check failed?)"; echo FF_ALL_DONE; exit 1; }
cat hls/queue.txt
bash hls/queue_worker.sh &
sleep 5
bash hls/queue_worker.sh &
wait
python3 hls/collect.py >/dev/null
grep -E '^variant|FeedForward' hls/results.csv
echo "$(date '+%F %T') FF_ALL_DONE"
