#!/usr/bin/env bash
# One worker of the feedback2 runs: takes designs from autocal/fb_list.txt not yet taken (mkdir lock).
R=/home/gaeunchae/Stream-HLS/experiments/compiler_gaps/recii
for rel in $(grep -v '^#' $R/autocal/fb_list.txt); do
  tag=$(echo $rel | sed 's#polybench/streamhls/##; s#/#_#g; s#_DSPs##')
  mkdir $R/fb2/$tag.lock 2>/dev/null || continue
  echo "$(date '+%F %T') start $tag (worker $1)" >> $R/fb2/batch.log
  python3 $R/autocal/feedback2.py --rel $rel --out $R/fb2/$tag > $R/fb2/$tag.out 2>&1
  echo "$(date '+%F %T') done $tag" >> $R/fb2/batch.log
done
echo "WORKER_DONE $1" >> $R/fb2/batch.log
