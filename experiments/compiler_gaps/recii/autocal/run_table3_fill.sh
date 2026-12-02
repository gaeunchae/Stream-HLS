#!/usr/bin/env bash
# Fill the missing RTL cells of the final-design table:
#   2560_opt5_k3mm_base   artifact design in 2025.1 (its 11-30 cosim was stopped before it ran)
#   2560_opt5_k3mm_tf     artifact kernel + tree-first pass (P = 1)
#   transformers_opt5_FeedForward_tf   same for FeedForward
# The FeedForward base / fbfinal4 cosims were queued earlier (autocal/run_ff_cosim.sh); their
# workers keep taking queue lines, so this adds one worker (at most 3 HLS jobs at once).
R=/home/gaeunchae/Stream-HLS/experiments/compiler_gaps/recii
cd "$R" || exit 1
command -v vitis-run >/dev/null || source /tool/Program/Xilinx/2025.1/Vitis/settings64.sh
echo "$(date '+%F %T') tf_setup start"
python3 hls/tf_setup.py --no-base --enqueue 'syn cosim' polybench/streamhls/2560_DSPs/opt5/k3mm transformers/opt5/FeedForward
grep -q '^2560_opt5_k3mm_base|' hls/queue.txt || echo '2560_opt5_k3mm_base|k3mm|syn cosim' >> hls/queue.txt
cat hls/queue.txt
bash hls/queue_worker.sh
echo "$(date '+%F %T') T3_WORKER_DONE"
