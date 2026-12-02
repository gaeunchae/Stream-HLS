#!/usr/bin/env bash
# One-slot HLS job queue. Lines of queue.txt: <variant_dir>|<kernel>|<modes...>
# Waits for an optional --after <file> before starting. Progress in queue.log.
H=/home/gaeunchae/Stream-HLS/experiments/compiler_gaps/recii/hls
RUN=/home/gaeunchae/Stream-HLS/experiments/compiler_gaps/headroom/scripts/run.sh
[ "${1:-}" = "--after" ] && { while [ ! -s "$2" ]; do sleep 30; done; }
touch $H/queue.txt
while true; do
  line=$(flock $H/queue.txt sh -c "head -1 $H/queue.txt; sed -i 1d $H/queue.txt")
  [ -z "$line" ] && { echo "$(date '+%F %T') queue empty, exit" >> $H/queue.log; exit 0; }
  IFS='|' read -r vdir k modes <<< "$line"
  echo "$(date '+%F %T') start $vdir $k $modes" >> $H/queue.log
  $RUN $H/$vdir $k $modes; rc=$?
  echo "RUN_EXIT $rc" >> $H/$vdir/run_status.txt
  echo "$(date '+%F %T') done  $vdir rc=$rc" >> $H/queue.log
done
