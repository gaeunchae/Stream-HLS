#!/usr/bin/env bash
# Synthesis-in-the-loop runs for the designs in autocal/fb_list.txt (artifact rel paths), 3 at a time.
R=/home/gaeunchae/Stream-HLS/experiments/compiler_gaps/recii
mkdir -p $R/fb
run() {
  rel=$1; tag=$(echo $rel | sed 's#polybench/streamhls/##; s#/#_#g; s#_DSPs##')
  [ -f $R/fb/$tag/summary.json ] && exit 0
  python3 $R/autocal/feedback.py --rel $rel --out $R/fb/$tag > $R/fb/$tag.out 2>&1
  echo "$(date '+%F %T') done $tag" >> $R/fb/batch.log
}
export -f run; export R
echo "$(date '+%F %T') start $(wc -l < $R/autocal/fb_list.txt) designs" >> $R/fb/batch.log
grep -v '^#' $R/autocal/fb_list.txt | xargs -P 3 -I{} bash -c 'run {}'
echo FB_DONE >> $R/fb/batch.log
